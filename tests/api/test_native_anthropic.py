"""Messages ingress chooses one native contract before lossy processing."""

import json
from typing import cast
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.model_refs import ModelFallback
from free_claude_code.config.settings import Settings
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.base import BaseProvider
from tests.api.support import create_test_app
from tests.providers.support import without_empty_reasoning
from tests.providers.test_anthropic_fallback_reasoning import model_metadata
from tests.providers.test_anthropic_provider import native_body, provider
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_payload,
    response_object,
    string_payload,
)


@pytest.mark.parametrize("effort", ["inherit", "client", "off", "low", "high", "max"])
def test_native_fallback_applies_selected_effort_after_passthrough_primary(
    effort: str,
) -> None:
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=model_metadata() | {"id": "backup"})
        body = decode_object(request.content)
        sent.append(body)
        if body["model"] == "primary":
            return httpx.Response(
                403,
                json={"error": {"type": "permission_error", "message": "unavailable"}},
            )
        return httpx.Response(
            200,
            json={
                "stop_reason": "end_turn",
                "type": "message",
                "model": "backup",
                "content": [],
            },
        )

    app = create_test_app(
        Settings(
            MODEL="anthropic/primary",
            MODEL_FALLBACKS=[{"model": "anthropic/backup", "reasoning": effort}],
        ),
        providers={"anthropic": provider(handle)},
    )
    body = native_body()
    body["thinking"] = {"type": "enabled", "budget_tokens": 6000, "display": "omitted"}
    body["output_config"] = {"effort": "medium", "format": {"type": "json_schema"}}
    with TestClient(app) as client:
        response = client.post("/v1/messages", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["model"] == body["model"]
    assert without_empty_reasoning(sent[0]) == body | {"model": "primary"}
    assert (
        without_empty_reasoning(sent[1]["messages"]) == body["messages"]
        and sent[1]["tools"] == body["tools"]
    )
    if effort in {"inherit", "client"}:
        assert without_empty_reasoning(sent[1]) == body | {"model": "backup"}
    elif effort == "off":
        assert sent[1]["thinking"] == {"type": "disabled"}
        assert sent[1]["output_config"] == {"format": {"type": "json_schema"}}
    else:
        assert sent[1]["thinking"] == {"type": "adaptive", "display": "omitted"}
        assert object_payload(sent[1]["output_config"])["effort"] == effort


def test_native_ingress_preserves_extensions_and_bypasses_local_processing() -> None:
    sent = []
    beta = "dangerous-tool-use-2026-09-03"
    results = [{"type": "dangerous_tool_use", "tool_use_id": "tool_1"}]

    def handle(request: httpx.Request) -> httpx.Response:
        assert request.headers["anthropic-beta"] == beta
        sent.append(decode_object(request.content))
        return httpx.Response(
            200,
            json={
                "type": "message",
                "model": "claude-test",
                "content": [{"type": "new_hosted_result", "value": 42}],
                "stop_reason": "pause_turn",
                "safeguard_results": results,
            },
        )

    p = provider(handle)
    settings = settings_from_env(
        {
            "MODEL": "anthropic/claude-test",
            "ANTHROPIC_API_KEY": "key",
            "ENABLE_WEB_SERVER_TOOLS": False,
        }
    )
    app = create_test_app(settings, providers={"anthropic": p})
    body = native_body()
    body["model"] = "claude-sonnet-client-alias"
    body["safeguards"] = [{"type": "dangerous_tool_use"}]
    with (
        patch(
            "free_claude_code.runtime.provider_manager.ProviderGenerationLease.wait_for_token_estimation",
            side_effect=AssertionError("native token wait"),
        ),
        patch(
            "free_claude_code.api.routes.get_token_count",
            side_effect=AssertionError("native counting"),
        ),
        patch(
            "free_claude_code.application.web_tools.service.WebToolService.try_stream_messages",
            side_effect=AssertionError("local tools"),
        ),
        TestClient(app) as client,
    ):
        response = client.post(
            "/v1/messages", json=body, headers={"anthropic-beta": beta}
        )
    assert response.status_code == 200, response.text
    assert response.json()["model"] == body["model"]
    assert response.json()["stop_reason"] == "pause_turn"
    assert response.json()["safeguard_results"] == results
    assert without_empty_reasoning(sent) == [{**body, "model": "claude-test"}]


@pytest.mark.parametrize(
    "native, stream", [(True, True), (False, True), (False, False)]
)
def test_only_native_anthropic_relays_server_review_results(
    native: bool, stream: bool
) -> None:
    from free_claude_code.core.anthropic.sse import parse_sse_text
    from tests.api.test_four_protocol_matrix import matrix_app
    from tests.providers.test_anthropic_messages_transport import _events, _sse

    beta = "dangerous-tool-use-2026-09-03"
    results = [{"type": "dangerous_tool_use", "tool_use_id": "tool_1"}]
    events = _events()
    object_payload(events[0]["message"])["safeguard_results"] = results
    delta = next(event for event in events if event["type"] == "message_delta")
    delta["safeguard_results"] = results
    object_payload(delta["delta"])["safeguard_results"] = results

    def handle(request: httpx.Request) -> httpx.Response:
        assert ("safeguards" in decode_object(request.content)) == native
        assert (beta in request.headers.get("anthropic-beta", "")) == native
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(*events)
        )

    app = (
        create_test_app(
            Settings(MODEL="anthropic/native"),
            providers={"anthropic": provider(handle)},
        )
        if native
        else matrix_app("messages", native_reply=handle)
    )
    with TestClient(app) as client:
        response = client.post(
            "/v1/messages",
            headers={"anthropic-beta": beta},
            json={
                "model": "public",
                "messages": [{"role": "user", "content": "hello"}],
                "safeguards": [{"type": "dangerous_tool_use"}],
                "stream": stream,
                "max_tokens": 64,
            },
        )
    assert response.status_code == 200, response.text
    assert "hello" in response.text
    if stream:
        expected = events if native else _events()
        object_payload(expected[0]["message"])["model"] = "public"
        assert [event.data for event in parse_sse_text(response.text)] == expected
    else:
        assert "safeguard_results" not in response_object(response)


def test_native_ingress_forwards_system_turns_for_upstream_to_judge() -> None:
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(decode_object(request.content))
        return httpx.Response(
            200,
            json={
                "type": "message",
                "model": "claude-test",
                "content": [],
                "stop_reason": "end_turn",
            },
        )

    app = create_test_app(
        settings_from_env(
            {"MODEL": "anthropic/claude-test", "ANTHROPIC_API_KEY": "key"}
        ),
        providers={"anthropic": provider(handle)},
    )
    body = native_body()
    body["messages"] = [
        *array_payload(body["messages"]),
        {"role": "system", "content": "reminder", "clear_at": "next_user_message"},
        {"role": "user", "content": "again"},
    ]
    with TestClient(app) as client:
        response = client.post(
            "/v1/messages",
            headers={"User-Agent": "claude-cli/2.1.288 (external, cli)"},
            json=body,
        )
    assert response.status_code == 200, response.text
    assert (
        object_payload(without_empty_reasoning(sent[0]))["messages"] == body["messages"]
    )


def test_native_fallback_excludes_compatibility_and_preserves_alias() -> None:
    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        body = decode_object(request.content)
        sent.append(body)
        if body["model"] == "primary":
            return httpx.Response(
                403,
                json={
                    "type": "error",
                    "error": {"type": "permission_error", "message": "unavailable"},
                },
            )
        return httpx.Response(
            200,
            json={
                "stop_reason": "end_turn",
                "type": "message",
                "model": "backup",
                "content": [],
            },
        )

    settings = settings_from_env(
        {
            "MODEL": "anthropic/primary",
            "ANTHROPIC_API_KEY": "key",
            "MODEL_FALLBACKS": [
                ModelFallback(model="nvidia_nim/never"),
                ModelFallback(model="anthropic/backup"),
            ],
        }
    )
    app = create_test_app(settings, providers={"anthropic": provider(handle)})
    body = native_body()
    with TestClient(app) as client:
        response = client.post("/v1/messages", json=body)
    assert response.status_code == 200, response.text
    assert response.json()["model"] == body["model"]
    assert [item["model"] for item in sent] == ["primary", "backup"]
    assert sent[-1]["tools"] == body["tools"]


def test_compatibility_ingress_still_rejects_unknown_blocks() -> None:
    app = create_test_app(Settings())
    with TestClient(app) as client:
        response = client.post("/v1/messages", json=native_body())
    assert response.status_code == 422


def test_leading_pings_allow_exhausted_primary_to_reach_native_fallback() -> None:
    from free_claude_code.core.anthropic.sse import parse_sse_text
    from tests.providers.test_anthropic_messages_transport import Wire, _events, _sse

    calls = []
    wires = []

    def handle(request: httpx.Request) -> httpx.Response:
        model = decode_object(request.content)["model"]
        calls.append(model)
        events: list[JsonObject] = (
            [{"type": "error", "error": {"type": "overloaded_error"}}]
            if model == "primary"
            else _events()
        )
        wire = Wire([_sse({"type": "ping"}, *events)])
        wires.append(wire)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=wire
        )

    app = create_test_app(
        Settings(
            MODEL="anthropic/primary",
            MODEL_FALLBACKS=[
                ModelFallback(model="nvidia_nim/excluded"),
                ModelFallback(model="anthropic/backup"),
            ],
        ),
        providers={"anthropic": provider(handle)},
    )
    body = native_body(True)
    with TestClient(app) as client:
        response = client.post("/v1/messages", json=body)
    assert response.status_code == 200, response.text
    events = parse_sse_text(response.text)
    assert events[0].event == "message_start"
    assert object_payload(events[0].data["message"])["model"] == body["model"]
    assert events[-1].event == "message_stop"
    assert calls == ["primary", "primary", "backup"]
    assert all(wire.closed for wire in wires)


def test_stream_failure_after_metadata_exhausts_then_uses_fallback() -> None:
    from free_claude_code.core.anthropic.sse import parse_sse_text
    from tests.providers.test_anthropic_messages_transport import _events, _sse

    requests = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=_sse(
                _events()[0],
                {
                    "type": "error",
                    "error": {"type": "overloaded_error", "message": "late failure"},
                    "request_id": "anthropic-req-evidence",
                },
            ),
        )

    settings = settings_from_env(
        {
            "MODEL": "anthropic/primary",
            "ANTHROPIC_API_KEY": "key",
            "MODEL_FALLBACKS": [ModelFallback(model="anthropic/backup")],
        }
    )
    app = create_test_app(settings, providers={"anthropic": provider(handle)})
    with TestClient(app) as client:
        response = client.post("/v1/messages", json=native_body(True))
    assert response.status_code == 200
    events = parse_sse_text(response.text)
    assert [event.event for event in events] == ["error"]
    assert "anthropic-req-evidence" in response.text
    assert len(requests) == 4
    assert json.loads(requests[0].content) == json.loads(requests[1].content)
    assert json.loads(requests[2].content) == json.loads(requests[3].content)
    assert [decode_object(request.content)["model"] for request in requests] == [
        "primary",
        "primary",
        "backup",
        "backup",
    ]


@pytest.mark.parametrize("view", ["claude", "claude-desktop", "messages"])
@pytest.mark.parametrize("thinking", [False, True, None])
def test_native_model_catalog_does_not_advertise_ignored_thinking_variant(
    view: str, thinking: bool | None
) -> None:
    from free_claude_code.application.model_metadata import ProviderModelInfo
    from free_claude_code.core.gateway_model_ids import decode_gateway_model_id
    from tests.api.support import provider_manager_for_app

    app = create_test_app(
        settings_from_env({"MODEL": "anthropic/selected", "ANTHROPIC_API_KEY": "key"})
    )
    provider_manager_for_app(app).cache_model_infos(
        "anthropic", [ProviderModelInfo("selected", supports_thinking=thinking)]
    )
    with TestClient(app) as client:
        rows = response_object(client.get(f"/v1/models?view={view}"))
    native = [
        row
        for row in array_payload(rows["data"])
        if "anthropic" in string_payload(object_payload(row)["display_name"])
    ]
    assert len(native) == 1
    decoded = decode_gateway_model_id(string_payload(object_payload(native[0])["id"]))
    assert decoded is None or not decoded.force_reasoning_off
    if view == "messages":
        assert rows["default_model_id"] == "anthropic/selected"


def test_native_proxy_auth_remains_separate_from_upstream_key() -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(
            200, json={"stop_reason": "end_turn", "type": "message", "content": []}
        )

    settings = settings_from_env(
        {
            "MODEL": "anthropic/selected",
            "ANTHROPIC_API_KEY": "api-key",
            "ANTHROPIC_AUTH_TOKEN": "proxy-secret",
            "PROXY_AUTH_ENABLED": True,
        }
    )
    app = create_test_app(settings, providers={"anthropic": provider(handle)})
    with TestClient(app) as client:
        denied = client.post(
            "/v1/messages", json=native_body(), headers={"x-api-key": "api-key"}
        )
        accepted = client.post(
            "/v1/messages",
            json=native_body(),
            headers={"Authorization": "Bearer proxy-secret"},
        )
    assert denied.status_code in {401, 403}
    assert accepted.status_code == 200
    assert len(calls) == 1
    assert calls[0].headers["Authorization"] == "Bearer upstream-secret"


def test_compatibility_primary_keeps_conversion_when_anthropic_is_fallback() -> None:
    from tests.api.model_fallback_support import (
        ControlledFallbackProvider,
        execution_failure,
    )
    from tests.providers.test_anthropic_discovery import metadata
    from tests.providers.test_anthropic_messages_transport import _events, _sse

    sent = []

    def handle(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(200, json=metadata("backup", True))
        sent.append(decode_object(request.content))
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=_sse(*_events())
        )

    primary = ControlledFallbackProvider(
        failure=execution_failure("primary unavailable")
    )
    settings = settings_from_env(
        {
            "MODEL": "nvidia_nim/primary",
            "ANTHROPIC_API_KEY": "key",
            "MODEL_FALLBACKS": [ModelFallback(model="anthropic/backup")],
            "REASONING_POLICY": "off",
        }
    )
    p = provider(handle)
    app = create_test_app(
        settings, providers={"nvidia_nim": cast(BaseProvider, primary), "anthropic": p}
    )
    with (
        patch.object(
            p, "stream_native_messages", side_effect=AssertionError("contract changed")
        ),
        TestClient(app) as client,
    ):
        response = client.post(
            "/v1/messages",
            json={
                "model": "client-alias",
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 32000,
            },
        )
    assert response.status_code == 200, response.text
    assert sent[0]["thinking"] == {"type": "disabled"}
    assert sent[0]["max_tokens"] == 8192
    assert sent[0]["stream"] is True
    assert response.json()["model"] == "client-alias"
