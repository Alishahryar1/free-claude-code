"""Exercise Xindu discovery and model routing through the real OpenAI SDK."""

from unittest.mock import patch

import httpx2
import pytest

from free_claude_code.application.model_metadata import ProviderModelInfo
from free_claude_code.application.response_collection import (
    WireProtocol,
    collect_response,
)
from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.runtime import build_provider_config
from free_claude_code.providers.xindu import XinduProvider
from tests.providers.chat_support import chat_success
from tests.providers.gemini_support import ingress_request
from tests.providers.responses_support import completed_event, responses_sse, text_delta
from tests.providers.support import (
    immediate_admission,
    list_models_with_responses,
    make_provider_config,
    stream_provider_request,
)
from tests.wire_payload import decode_object, object_array

pytestmark = pytest.mark.asyncio

_TOOL_HISTORY: list[JsonObject] = [
    {"role": "user", "content": "Read the file."},
    {
        "type": "function_call",
        "call_id": "call_read",
        "name": "read_file",
        "arguments": '{"path":"notes.txt"}',
    },
    {"type": "function_call_output", "call_id": "call_read", "output": "notes"},
]


def _provider() -> XinduProvider:
    settings = settings_from_env(
        {"XINDU_API_KEY": "xindu-test-key", "OPENAI_API_KEY": "unrelated-key"}
    )
    return XinduProvider(
        build_provider_config(PROVIDER_CATALOG["xindu"], settings),
        admission=immediate_admission(provider_name="xindu", max_attempts=1),
    )


@pytest.mark.parametrize("key", [None, "", "   "])
async def test_blank_credentials_never_create_an_sdk_client(key: str | None) -> None:
    config = make_provider_config(api_key=key, base_url="https://xindu.xyz/v1")
    with patch("free_claude_code.providers.openai_chat.client.AsyncOpenAI") as client:
        with pytest.raises(ValueError, match="XINDU_API_KEY"):
            _ = XinduProvider(
                config, admission=immediate_admission(provider_name="xindu")
            )
        client.assert_not_called()


async def test_xindu_discovers_only_models_returned_for_the_key() -> None:
    models = ["gpt-6.3-astra", "vendor/new-model"]
    response = httpx2.Response(200, json={"data": [{"id": model} for model in models]})

    infos = await list_models_with_responses(_provider(), response)

    assert infos == frozenset(ProviderModelInfo(model) for model in models)
    assert str(response.request.url) == "https://xindu.xyz/v1/models"
    assert response.request.headers["authorization"] == "Bearer xindu-test-key"


@pytest.mark.parametrize("wire", ["messages", "responses", "chat", "gemini"])
@pytest.mark.parametrize(
    ("model", "endpoint"),
    [
        ("gpt-6.3-astra", "responses"),
        ("claude-opus-5-6", "chat/completions"),
        ("gemini-4-argon", "chat/completions"),
        ("vendor/gpt-6.3-astra", "chat/completions"),
        ("gpt-6.3-astra-preview", "chat/completions"),
    ],
)
async def test_xindu_routes_by_upstream_model(
    wire: WireProtocol, model: str, endpoint: str
) -> None:
    sent: list[httpx2.Request] = []

    def reply(request: httpx2.Request) -> httpx2.Response:
        sent.append(request)
        if endpoint == "responses":
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                text=responses_sse(text_delta("wire answer"), completed_event()),
            )
        return chat_success("wire answer")

    history = _TOOL_HISTORY if wire == "responses" else None
    request = ingress_request(wire, history).model_copy(update={"model": model})
    provider = _provider()
    try:
        with patch.object(
            httpx2.AsyncHTTPTransport,
            "handle_async_request",
            httpx2.MockTransport(reply).handle_async_request,
        ):
            stream = stream_provider_request(
                provider, wire, request, response_model="public-alias"
            )
            frames = await collect_response(stream, protocol=wire)
    finally:
        await provider.cleanup()

    assert "wire answer" in "".join(frames)
    (outbound,) = sent
    assert outbound.method == "POST"
    assert str(outbound.url) == f"https://xindu.xyz/v1/{endpoint}"
    assert outbound.headers["authorization"] == "Bearer xindu-test-key"
    body = decode_object(outbound.content)
    assert body["model"] == model
    assert body["stream"] is True
    if wire == "messages":
        limit = "max_output_tokens" if endpoint == "responses" else "max_tokens"
        assert body[limit] == 100
    if endpoint == "responses":
        assert body["store"] is False
        assert "messages" not in body
        assert "input" in body
        if wire == "responses":
            assert object_array(body["input"])[-2:] == _TOOL_HISTORY[-2:]
    else:
        assert "input" not in body
        messages = object_array(body["messages"])
        if wire == "responses":
            assert object_array(messages[-2]["tool_calls"])[0]["id"] == "call_read"
            assert messages[-1] == {
                "role": "tool",
                "tool_call_id": "call_read",
                "content": "notes",
            }
