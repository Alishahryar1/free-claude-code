"""Tests for the Sidehop OpenAI-chat profile and catalog."""

import json
from collections.abc import AsyncIterator
from types import SimpleNamespace

import httpx2
import pytest

from free_claude_code.application.model_fallback import stream_model_candidates
from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.routing import (
    ProviderModelCandidate,
    ProviderModelTarget,
)
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.config.provider_catalog import (
    PROVIDER_CATALOG,
    SIDEHOP_DEFAULT_BASE,
)
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.chat_completions.response import ChatResponseAccumulator
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.gemini import GeminiRequest
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import ReasoningEffort, ReasoningPolicy
from free_claude_code.core.stream_delivery import (
    StreamDeliveryState,
    bind_stream_delivery,
)
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.stream_recovery import ContinuationSeed
from free_claude_code.providers.model_listing import ModelListResponseError
from free_claude_code.providers.openai_chat import OpenAIChatProvider
from tests.providers.history_support import history_harness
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
    stream_provider_request,
)
from tests.wire_payload import array_payload, decode_object, object_payload

_MODEL = "deepseek-v4.1-flash-1214-uncensored"


def _provider() -> OpenAIChatProvider:
    return profiled_provider(
        "sidehop",
        make_provider_config(api_key="test-sidehop-key", base_url=SIDEHOP_DEFAULT_BASE),
        admission=immediate_admission(provider_name="sidehop", max_attempts=1),
    )


@pytest.fixture
def sidehop_provider() -> OpenAIChatProvider:
    return _provider()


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


_Request = ChatRequest | MessagesRequest | OpenAIResponsesRequest | GeminiRequest
_PARAMETERS: JsonObject = {"type": "object", "properties": {}}


def _tool_request(wire: str, model: str, *, forced: str | None) -> _Request:
    """Offer one tool, optionally requiring any tool or that exact tool."""
    if wire == "messages":
        choice: JsonObject = {"type": {None: "auto", "any": "any"}.get(forced, "tool")}
        if choice["type"] == "tool":
            choice["name"] = "look"
        return MessagesRequest.model_validate(
            {
                "model": model,
                "messages": [{"role": "user", "content": "go"}],
                "tools": [{"name": "look", "input_schema": _PARAMETERS}],
                "tool_choice": choice,
            }
        )
    if wire == "gemini":
        config: JsonObject = {"mode": "AUTO" if forced is None else "ANY"}
        if forced == "named":
            config["allowedFunctionNames"] = ["look"]
        return GeminiRequest.model_validate(
            {
                "model": model,
                "contents": [{"role": "user", "parts": [{"text": "go"}]}],
                "tools": [{"functionDeclarations": [{"name": "look"}]}],
                "toolConfig": {"functionCallingConfig": config},
            }
        )
    function: JsonObject = {"name": "look", "parameters": _PARAMETERS}
    if wire == "responses":
        named: JsonObject = {"type": "function", "name": "look"}
        return OpenAIResponsesRequest.model_validate(
            {
                "model": model,
                "input": "go",
                "tools": [{"type": "function", **function}],
                "tool_choice": {None: "auto", "any": "required"}.get(forced, named),
            }
        )
    named = {"type": "function", "function": {"name": "look"}}
    return ChatRequest.model_validate(
        {
            "model": model,
            "messages": [{"role": "user", "content": "go"}],
            "tools": [{"type": "function", "function": function}],
            "tool_choice": {None: "auto", "any": "required"}.get(forced, named),
        }
    )


def _chat_events(*deltas: JsonObject) -> list[JsonObject]:
    return [
        {
            "id": "chatcmpl-1",
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "upstream",
            "choices": [
                {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": "stop" if delta is deltas[-1] else None,
                }
            ],
        }
        for delta in deltas
    ]


async def _run(
    wire: str,
    request: _Request,
    *deltas: JsonObject,
    reasoning: ReasoningPolicy = REASONING_DEFAULT,
) -> tuple[list[JsonObject], list[str]]:
    """Return the bodies Sidehop received and the frames the client received."""
    async with history_harness(
        "chat",
        lambda _bodies: (200, _chat_events(*deltas)),
        chat_provider_factory=_provider,
    ) as (_, bodies, provider):
        stream = stream_provider_request(provider, wire, request, reasoning=reasoning)
        frames = [frame async for output in stream for frame in output.frames]
        return bodies, frames


_WIRES = ["messages", "responses", "chat", "gemini"]


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", _WIRES)
@pytest.mark.parametrize("forced", ["any", "named"])
@pytest.mark.parametrize(
    "model", ["glm-5.4", "glm-4.7-flash-heretic", "qwen3.6-plus-uncensored"]
)
async def test_rejects_forced_tool_call_the_model_treats_as_optional(
    wire: str, forced: str, model: str
) -> None:
    with pytest.raises(ExecutionFailure, match=f"{model} cannot be forced") as raised:
        _ = await _run(
            wire, _tool_request(wire, model, forced=forced), {"content": "No tool."}
        )
    assert raised.value.kind is FailureKind.INVALID_REQUEST
    assert raised.value.status_code == 400


@pytest.mark.asyncio
async def test_forced_tool_call_falls_back_to_a_model_that_honors_it() -> None:
    models = ("glm-5.4", "glm-5.3")
    state = StreamDeliveryState()
    async with history_harness(
        "chat",
        lambda _bodies: (200, _chat_events({"content": "Done."})),
        chat_provider_factory=_provider,
    ) as (_, bodies, provider):

        async def open_candidate(
            index: int,
            _candidate: ProviderModelCandidate,
            _continuation: ContinuationSeed | None,
        ) -> AsyncIterator[StreamOutput]:
            request = _tool_request("chat", models[index], forced="any")
            return stream_provider_request(provider, "chat", request)

        with bind_stream_delivery(state):
            frames = [
                frame
                async for output in stream_model_candidates(
                    tuple(
                        ProviderModelCandidate(
                            ProviderModelTarget("sidehop", model, f"sidehop/{model}")
                        )
                        for model in models
                    ),
                    open_candidate,
                    get_delivery=lambda: state,
                    request_id="sidehop-forced-tool",
                    wire_api="chat",
                )
                for frame in output.frames
            ]

    assert [(body["model"], body["tool_choice"]) for body in bodies] == [
        ("glm-5.3", "required")
    ]
    assert "Done." in "".join(frames)


@pytest.mark.asyncio
@pytest.mark.parametrize("wire", _WIRES)
@pytest.mark.parametrize(
    ("model", "forced"), [("glm-5.4", None), ("glm-5.3", "any"), ("glm-5.3", "named")]
)
async def test_sends_tool_choices_the_model_honors(
    wire: str, model: str, forced: str | None
) -> None:
    bodies, _ = await _run(
        wire, _tool_request(wire, model, forced=forced), {"content": "Done."}
    )

    choice = bodies[0].get("tool_choice")
    if forced is None:
        assert choice in (None, "auto")
    else:
        assert choice == "required" or object_payload(choice)["type"] == "function"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["auto", "required"])
async def test_allowed_tools_is_rejected_only_when_required(mode: str) -> None:
    request = _tool_request("chat", "glm-5.4", forced=None)
    choice: JsonObject = {
        "type": "allowed_tools",
        "allowed_tools": {
            "mode": mode,
            "tools": [{"type": "function", "function": {"name": "look"}}],
        },
    }
    request = request.model_copy(update={"tool_choice": choice})

    if mode == "required":
        with pytest.raises(ExecutionFailure, match="cannot be forced"):
            _ = await _run("chat", request, {"content": "No tool."})
        return
    bodies, _ = await _run("chat", request, {"content": "Done."})
    assert bodies[0]["tool_choice"] == choice


@pytest.mark.asyncio
@pytest.mark.parametrize("reasoning", [REASONING_OFF, REASONING_ON])
async def test_native_chat_shows_reasoning_only_when_enabled(
    reasoning: ReasoningPolicy,
) -> None:
    bodies, frames = await _run(
        "chat",
        _tool_request("chat", "mistral-5-flash", forced=None),
        {"role": "assistant", "reasoning_content": "Private thought."},
        {"content": "Answer."},
        reasoning=reasoning,
    )
    response = ChatResponseAccumulator()
    for frame in frames[:-1]:
        response.feed(decode_object(frame.removeprefix("data: ")))
    response.finish()
    message = json.dumps(response.result()["choices"])

    off = reasoning is REASONING_OFF
    assert bodies[0]["reasoning_effort"] == ("low" if off else "medium")
    assert ("Private thought." in "".join(frames)) is not off
    assert ("reasoning_content" in message) is not off
    assert "Answer." in message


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
