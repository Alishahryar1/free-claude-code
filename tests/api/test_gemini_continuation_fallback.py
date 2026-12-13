"""Generic fallback into signed Gemini output remains replayable next turn."""

import json
from collections.abc import Callable
from unittest.mock import patch

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from free_claude_code.config.model_refs import ModelFallback
from free_claude_code.config.settings import Settings
from free_claude_code.providers.gemini import GeminiProvider
from free_claude_code.providers.open_router import OpenRouterProvider
from tests.api.support import create_test_app
from tests.api.test_delivered_stream_recovery import text_events
from tests.api.test_four_protocol_matrix import (
    ingress_request,
    reply_history,
    response_value,
    tool_reply,
)
from tests.api.test_gemini_continuation_replay import body, native
from tests.providers.support import immediate_admission, make_provider_config
from tests.wire_payload import decode_object, object_array


def fallback_app(
    primary: str,
    chat_reply: Callable[[httpx2.Request], httpx2.Response],
    gemini_reply: Callable[[httpx.Request], httpx.Response],
):
    sdk = AsyncOpenAI(
        api_key="test",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(chat_reply)),
        max_retries=0,
    )
    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", return_value=sdk
    ):
        chat = OpenRouterProvider(
            make_provider_config(api_key="test", base_url="https://chat.invalid/v1"),
            admission=immediate_admission(max_attempts=1),
        )
    gemini = GeminiProvider(
        make_provider_config(api_key="test", base_url="https://google.invalid/v1beta"),
        admission=immediate_admission(max_attempts=1),
        transport=httpx.MockTransport(gemini_reply),
    )
    models = ["open_router/primary", "gemini/models/backup"]
    if primary == "gemini":
        models.reverse()
    return create_test_app(
        Settings(
            MODEL=models[0],
            MODEL_FALLBACKS=[ModelFallback(model=models[1])],
        ),
        providers={"open_router": chat, "gemini": gemini},
    )


@pytest.mark.parametrize("wire", ["messages", "chat", "responses", "gemini"])
def test_fallback_into_gemini_and_followup(wire: str) -> None:
    calls = []

    def chat_reply(request: httpx2.Request):
        calls.append(("chat", decode_object(request.content)))
        if len(calls) > 1:
            return httpx2.Response(429, json={"error": {"message": "rate limited"}})
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(
                "data: " + json.dumps(e) + "\n\n"
                for e in text_events("chat", "The answer ", complete=False)
            ),
        )

    def gemini_reply(request: httpx.Request):
        calls.append(("gemini", decode_object(request.content)))
        event = native(
            "is 42." if sum(k == "gemini" for k, b in calls) == 1 else "FOLLOWUP_OK",
            True,
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="data: " + json.dumps(event) + "\n\n",
        )

    app = fallback_app("chat", chat_reply, gemini_reply)
    first = (
        {"role": "user", "parts": [{"text": "hello"}]}
        if wire == "gemini"
        else {"role": "user", "content": "hello"}
    )
    path, request = body(wire, [first])
    with TestClient(app) as client:
        response = client.post(path, json=request)
        value = response_value(response, wire, True)
        assert [k for k, b in calls] == ["chat", "gemini"]
        if wire == "messages":
            history = [
                first,
                {"role": "assistant", "content": value["content"]},
                {"role": "user", "content": "next"},
            ]
        elif wire == "chat":
            history = [
                first,
                value["choices"][0]["message"],
                {"role": "user", "content": "next"},
            ]
        elif wire == "responses":
            history = [first, *value["output"], {"role": "user", "content": "next"}]
        else:
            history = [
                first,
                value["candidates"][0]["content"],
                {"role": "user", "parts": [{"text": "next"}]},
            ]
        _, request = body(wire, history)
        response = client.post(path, json=request)
        response_value(response, wire, True)
        assert "FOLLOWUP_OK" in response.text
        assert [k for k, b in calls] == ["chat", "gemini", "chat", "gemini"]
        assert "test-native-signature" not in json.dumps(calls[2][1])
        assert "test-native-signature" in json.dumps(calls[3][1])


@pytest.mark.parametrize("primary", ["chat", "gemini"])
@pytest.mark.parametrize("limited_turn", [None, 1, 2])
def test_rate_limit_switch_is_scoped_to_one_request(
    primary: str, limited_turn: int | None
) -> None:
    backup = "gemini" if primary == "chat" else "chat"
    attempts: list[tuple[int, str]] = []
    turn = 1

    def reply(protocol: str, payload: bytes):
        attempts.append((turn, protocol))
        response = httpx.Response if protocol == "gemini" else httpx2.Response
        if turn == 2:
            assert payload.count(b"tool-value") == payload.count(b"kept") == 1
            issuer = backup if limited_turn == 1 else primary
            assert (b"native-google-signature" in payload) == (
                protocol == issuer == "gemini"
            )
            assert (b"opaque-original" in payload) == (protocol == issuer == "chat")
        if turn == limited_turn and protocol == primary:
            return response(
                429,
                json={
                    "error": {
                        "code": 429,
                        "message": "rate limited",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            )
        if turn == 1:
            return tool_reply(protocol)
        events = (
            [native("Done.", True)]
            if protocol == "gemini"
            else text_events("chat", "Done.")
        )
        return response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        )

    def chat_reply(request: httpx2.Request):
        result = reply("chat", request.content)
        assert isinstance(result, httpx2.Response)
        return result

    def gemini_reply(request: httpx.Request):
        result = reply("gemini", request.content)
        assert isinstance(result, httpx.Response)
        return result

    with TestClient(fallback_app(primary, chat_reply, gemini_reply)) as client:
        path, request = ingress_request("messages", True)
        first = response_value(client.post(path, json=request), "messages", True)
        assert (
            sum(block["type"] == "tool_use" for block in object_array(first["content"]))
            == 1
        )
        turn = 2
        _, request = ingress_request("messages", True, reply_history(first, "messages"))
        second = response_value(client.post(path, json=request), "messages", True)
        assert [
            block
            for block in object_array(second["content"])
            if block["type"] != "redacted_thinking"
        ] == [{"type": "text", "text": "Done."}]
    assert attempts == [
        (i, provider)
        for i in (1, 2)
        for provider in ([primary, backup] if i == limited_turn else [primary])
    ]
