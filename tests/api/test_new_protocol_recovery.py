"""New protocol paths extend a single delivered answer after truncation."""

import json

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient

from free_claude_code.core.json_types import JsonObject
from tests.api.support import provider_manager_for_app
from tests.api.test_delivered_stream_recovery import text_events
from tests.api.test_four_protocol_matrix import (
    ingress_request,
    matrix_app,
    response_value,
)
from tests.wire_payload import (
    decode_object,
    gemini_content,
    object_array,
    object_payload,
    response_text,
)

PAIRS = [(source, "chat") for source in ("chat", "messages", "responses", "gemini")] + [
    ("gemini", wire) for wire in ("messages", "responses", "gemini")
]


def native_text(text: str, complete: bool) -> list[JsonObject]:
    candidate: JsonObject = {
        "index": 0,
        "content": {"role": "model", "parts": [{"text": text}]},
    }
    if complete:
        candidate["finishReason"] = "STOP"
    return [
        {"responseId": "upstream", "modelVersion": "backend", "candidates": [candidate]}
    ]


@pytest.mark.parametrize(("source", "wire"), PAIRS)
def test_truncated_text_continues_without_duplicate_output(
    source: str, wire: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = []

    def reply(
        request: httpx.Request | httpx2.Request,
    ) -> httpx.Response | httpx2.Response:
        bodies.append(decode_object(request.content))
        text = "The answer is " if len(bodies) == 1 else "The answer is forty-two."
        events = (
            native_text(text, len(bodies) > 1)
            if source == "gemini"
            else text_events(source, text, complete=len(bodies) > 1)
        )
        if source == "chat" and len(bodies) > 1:
            object_array(events[0]["choices"])[0]["finish_reason"] = "stop"
            events = events[:1]
        raw = "".join(
            (f"event: {event['type']}\n" if source == "messages" else "")
            + f"data: {json.dumps(event)}\n\n"
            for event in events
        )
        response = (
            httpx.Response if source in {"messages", "gemini"} else httpx2.Response
        )
        return response(200, headers={"content-type": "text/event-stream"}, text=raw)

    app = matrix_app(source, native_reply=reply, sdk_reply=reply)
    with TestClient(app) as client:
        path, body = ingress_request(wire, True)
        response = client.post(path, json=body)
        value = response_value(response, wire, True)
        assert not bool(value.get("error")), response.text
        assert provider_manager_for_app(app).active_leases_by_generation() == {}
    assert len(bodies) == 2
    assert "The answer is " in json.dumps(bodies[1])
    if wire == "chat":
        assert response.text.count("data: [DONE]") == 1
    if wire == "gemini":
        parts = object_array(gemini_content(value)["parts"])
        assert all(part.get("thought") in (None, False) for part in parts)
    assert response_text(value, wire) == "The answer is forty-two."


@pytest.mark.parametrize("wire", ["messages", "responses"])
def test_fractional_output_field_does_not_break_continuation(wire: str) -> None:
    """Delivered frames keep Decimals, which an upstream request cannot encode."""
    bodies = []

    def reply(
        request: httpx.Request | httpx2.Request,
    ) -> httpx.Response | httpx2.Response:
        bodies.append(decode_object(request.content))
        if len(bodies) == 1:
            events = text_events(wire, "Half ", complete=False)
            text = (
                events[1]["content_block"] if wire == "messages" else events[2]["part"]
            )
            object_payload(text)["confidence"] = 0.25
        else:
            events = text_events(wire, "done.")
        raw = "".join(
            (f"event: {event['type']}\n" if wire == "messages" else "")
            + f"data: {json.dumps(event)}\n\n"
            for event in events
        )
        response = httpx.Response if wire == "messages" else httpx2.Response
        return response(200, headers={"content-type": "text/event-stream"}, text=raw)

    app = matrix_app(wire, native_reply=reply, sdk_reply=reply)
    with TestClient(app) as client:
        path, body = ingress_request(wire, True)
        response = client.post(path, json=body)
        value = response_value(response, wire, True)
    assert not bool(value.get("error")), response.text
    assert response_text(value, wire) == "Half done."
    assert len(bodies) == 2
    assert '"confidence": 0.25' in json.dumps(bodies[1])


@pytest.mark.parametrize(
    "item",
    [
        {"type": "function_call", "name": "read", "arguments": "{}"},
        {"type": "function_call_output", "output": "result"},
        {"role": "user", "content": [{"type": "input_text"}]},
    ],
)
def test_malformed_responses_history_is_rejected_before_native_gemini(
    item: JsonObject,
) -> None:
    calls = []

    def reply(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500)

    app = matrix_app("gemini", native_reply=reply)
    with TestClient(app) as client:
        response = client.post(
            "/v1/responses", json={"model": "public", "input": [item], "stream": True}
        )
    assert response.status_code == 400, response.text
    assert calls == []


@pytest.mark.parametrize(
    ("path", "body"),
    [
        (
            "/v1/messages",
            {
                "model": "public",
                "max_tokens": 100,
                "messages": [{"role": "user", "content": "hello"}],
                "context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]},
            },
        ),
        (
            "/v1/chat/completions",
            {
                "model": "public",
                "messages": [{"role": "user", "content": "hello"}],
                "tools": [
                    {
                        "type": "function",
                        "function": {
                            "name": "read",
                            "parameters": {"type": "object"},
                            "strict": True,
                        },
                    }
                ],
            },
        ),
        (
            "/v1/responses",
            {
                "model": "public",
                "stream": True,
                "input": "hello",
                "tools": [
                    {
                        "type": "function",
                        "name": "read",
                        "parameters": {"type": "object"},
                        "strict": True,
                    }
                ],
            },
        ),
    ],
)
def test_unsupported_native_gemini_controls_fail_before_inference(
    path: str, body: JsonObject
) -> None:
    calls = []

    def reply(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(500)

    with TestClient(matrix_app("gemini", native_reply=reply)) as client:
        response = client.post(path, json=body)
    assert response.status_code == 400, response.text
    assert calls == []


@pytest.mark.parametrize(
    "config",
    [
        {"responseMimeType": "application/json"},
        {"responseFormat": {"text": {"mimeType": "APPLICATION_JSON"}}},
    ],
)
def test_native_gemini_structured_output_never_continues_partial_json(
    config: JsonObject, monkeypatch: pytest.MonkeyPatch
) -> None:
    bodies = []

    def reply(request: httpx.Request) -> httpx.Response:
        bodies.append(decode_object(request.content))
        events = native_text(
            '{"x":' if len(bodies) == 1 else '{"y":1}', len(bodies) > 1
        )
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text="".join(f"data: {json.dumps(event)}\n\n" for event in events),
        )

    with TestClient(matrix_app("gemini", native_reply=reply)) as client:
        response = client.post(
            "/v1beta/models/public:streamGenerateContent?alt=sse",
            json={
                "contents": [{"role": "user", "parts": [{"text": "json"}]}],
                "generationConfig": config,
            },
        )
    assert len(bodies) == 1
    assert '"error"' in response.text
    assert '"finishReason": "STOP"' not in response.text
