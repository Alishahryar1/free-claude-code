"""Native commitment, cleanup, and count/continue workflows across API layers."""

import asyncio
import json
from collections.abc import AsyncIterator
from typing import override
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from starlette.types import Message

from free_claude_code.config.model_refs import ModelFallback
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.stream_delivery import (
    StreamDeliveryState,
    bind_stream_delivery,
)
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderOperationKind,
)
from tests.api.asgi_support import http_scope
from tests.api.support import create_test_app, provider_manager_for_app
from tests.api.test_native_token_count import count_body
from tests.providers.messages_support import Wire, messages_events, messages_sse
from tests.providers.support import without_empty_reasoning
from tests.providers.test_anthropic_provider import native_body, provider
from tests.wire_payload import decode_object, object_payload


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("status", "retry_after", "max_attempts"), [(529, "60", 1), (429, "3600", 10)]
)
@pytest.mark.asyncio
async def test_native_fallback_tries_other_model_during_primary_cooldown(
    stream: bool, status: int, retry_after: str, max_attempts: int
) -> None:
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        model = decode_object(request.content)["model"]
        calls.append(model)
        if model == "primary":
            return httpx.Response(
                status,
                headers={"retry-after": retry_after},
                json={
                    "error": {
                        "type": "rate_limit_error"
                        if status == 429
                        else "overloaded_error",
                        "message": "busy",
                    }
                },
            )
        if stream:
            return httpx.Response(
                200,
                headers={"content-type": "text/event-stream"},
                content=messages_sse(*messages_events()),
            )
        return httpx.Response(
            200,
            json={
                "type": "message",
                "model": model,
                "content": [],
                "stop_reason": "end_turn",
            },
        )

    controller = ProviderAdmissionController(
        provider_name="native-recovery-test",
        rate_limit=1_000_000,
        max_attempts=max_attempts,
        jitter=0,
    )
    upstream = provider(handle, admission=controller)
    app = create_test_app(
        Settings(
            MODEL="anthropic/primary",
            MODEL_FALLBACKS=[ModelFallback(model="anthropic/backup")],
        ),
        providers={"anthropic": upstream},
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="http://test"
    ) as client:
        for _ in range(2):
            response = await asyncio.wait_for(
                client.post("/v1/messages", json=native_body(stream)), timeout=2
            )
            assert response.status_code == 200, response.text
            if stream:
                assert "message_stop" in response.text
                assert "event: error" not in response.text
        direct = await asyncio.wait_for(
            client.post(
                "/v1/messages",
                json={**native_body(stream), "model": "anthropic/backup"},
            ),
            timeout=2,
        )
        assert direct.status_code == 200, direct.text
    assert calls == ["primary", "backup", "backup", "backup"]


def test_only_leading_pings_then_all_candidates_fail_returns_json_error() -> None:
    calls = []
    wires = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(decode_object(request.content)["model"])
        wire = Wire(
            [
                messages_sse(
                    {"type": "ping"},
                    {
                        "type": "error",
                        "error": {"type": "overloaded_error", "message": "busy"},
                        "request_id": "upstream-evidence",
                    },
                )
            ]
        )
        wires.append(wire)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=wire
        )

    app = create_test_app(
        Settings(
            MODEL="anthropic/primary",
            MODEL_FALLBACKS=[ModelFallback(model="anthropic/backup")],
        ),
        providers={"anthropic": provider(handle)},
    )
    with TestClient(app) as client:
        response = client.post("/v1/messages", json=native_body(True))
    assert response.status_code == 529, response.text
    assert response.headers["content-type"] == "application/json"
    assert response.headers["x-should-retry"] == "false"
    assert response.json()["error"]["type"] == "overloaded_error"
    assert "upstream-evidence" in response.text
    assert calls == ["primary", "primary", "backup", "backup"]
    assert all(wire.closed for wire in wires)
    assert provider_manager_for_app(app).active_leases_by_generation() == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("disconnect", [False, True])
async def test_leading_ping_timeout_or_disconnect_releases_all_resources(
    disconnect: bool,
) -> None:
    entered = asyncio.Event()
    calls = []

    class Pings(httpx.AsyncByteStream):
        closed = False

        @override
        async def __aiter__(self) -> AsyncIterator[bytes]:
            entered.set()
            yield messages_sse({"type": "ping"})
            if disconnect:
                await asyncio.Event().wait()
            raise httpx.ReadTimeout("No message started")

        @override
        async def aclose(self) -> None:
            self.closed = True

    wires = []

    def handle(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        wire = Pings()
        wires.append(wire)
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=wire
        )

    controller = ProviderAdmissionController(
        provider_name="native-recovery-test",
        rate_limit=1_000_000,
        rate_window=1.0,
        max_concurrency=1,
        max_attempts=2,
        base_delay=0.0,
        max_delay=0.0,
        jitter=0.0,
    )
    p = provider(handle, admission=controller)
    app = create_test_app(
        Settings(
            MODEL="anthropic/primary",
            MODEL_FALLBACKS=[ModelFallback(model="anthropic/backup")],
        ),
        providers={"anthropic": p},
    )
    manager = provider_manager_for_app(app)
    try:
        if disconnect:
            body = json.dumps(native_body(True)).encode()
            scope = http_scope()
            scope["headers"] = [(b"content-type", b"application/json")]
            sent = []
            pending = True

            async def receive() -> Message:
                nonlocal pending
                if pending:
                    pending = False
                    return {"type": "http.request", "body": body, "more_body": False}
                await entered.wait()
                return {"type": "http.disconnect"}

            async def send(message: Message) -> None:
                sent.append(message)

            await asyncio.wait_for(app(scope, receive, send), 2)
            assert without_empty_reasoning(sent) == []
        else:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app), base_url="http://test"
            ) as client:
                response = await asyncio.wait_for(
                    client.post("/v1/messages", json=native_body(True)), 2
                )
            assert response.status_code == 502, response.text
            assert response.json()["error"]["type"] == "api_error"
            assert "No message started" in response.json()["error"]["message"]
            assert response.headers["x-should-retry"] == "false"
        assert len(calls) == (1 if disconnect else 4)
        assert len(wires) == len(calls)
        assert all(wire.closed for wire in wires)
        assert manager.active_leases_by_generation() == {}
        # With concurrency one, a new operation can finish only if the old permit was released.
        with bind_stream_delivery(StreamDeliveryState()):
            execution = controller.start_execution()

        async def next_call() -> str:
            return "released"

        assert (
            await asyncio.wait_for(
                execution.run_call(
                    next_call, operation_kind=ProviderOperationKind.GENERATION
                ),
                1,
            )
            == "released"
        )
    finally:
        await manager.close()


def test_count_generate_and_continue_native_tool_history_with_recovery() -> None:
    sent = []
    result_block = {
        "type": "future_hosted_result",
        "tool_use_id": "srvtoolu_new",
        "content": {"payload": "hosted tool response " * 30},
    }
    events = messages_events(stop="pause_turn")
    events[1]["content_block"] = result_block
    del events[2]

    def handle(request: httpx.Request) -> httpx.Response:
        body = decode_object(request.content)
        sent.append(body)
        if len(sent) == 1:
            wire = Wire(
                [messages_sse({"type": "ping"}), httpx.ReadError("retry before start")]
            )
        elif body.get("stream") is True:
            wire = Wire([messages_sse({"type": "ping"}, *events)])
        else:
            return httpx.Response(
                200,
                json={
                    "type": "message",
                    "model": "primary",
                    "content": [result_block],
                    "stop_reason": "end_turn",
                },
            )
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=wire
        )

    app = create_test_app(
        Settings(MODEL="anthropic/primary", ENABLE_WEB_SERVER_TOOLS=False),
        providers={"anthropic": provider(handle)},
    )
    body = {**count_body(), "max_tokens": 512, "stream": True}
    with TestClient(app) as client:
        with patch(
            "free_claude_code.runtime.provider_manager.ProviderGenerationLease.resolve_provider",
            side_effect=AssertionError("local count"),
        ):
            initial_count = client.post("/v1/messages/count_tokens", json=body)
        response = client.post("/v1/messages", json=body)
        assert initial_count.status_code == 200, initial_count.text
        assert response.status_code == 200, response.text
        output = parse_sse_text(response.text)
        assert output[0].event == "message_start"
        assert object_payload(output[0].data["message"])["model"] == body["model"]
        returned = next(
            event.data["content_block"]
            for event in output
            if event.event == "content_block_start"
        )
        assert returned == result_block
        history = body["messages"]
        assert isinstance(history, list)
        continuation = {
            **body,
            "stream": False,
            "messages": [
                *history,
                {"role": "assistant", "content": [returned]},
                {"role": "user", "content": "continue"},
            ],
        }
        with patch(
            "free_claude_code.runtime.provider_manager.ProviderGenerationLease.resolve_provider",
            side_effect=AssertionError("local count"),
        ):
            next_count = client.post("/v1/messages/count_tokens", json=continuation)
        continued = client.post("/v1/messages", json=continuation)
    assert next_count.status_code == 200, next_count.text
    assert next_count.json()["input_tokens"] > initial_count.json()["input_tokens"]
    assert continued.status_code == 200, continued.text
    assert continued.json()["content"] == [result_block]
    assert continued.json()["model"] == body["model"]
    assert without_empty_reasoning(sent) == [
        {**body, "model": "primary"},
        {**body, "model": "primary"},
        {**continuation, "model": "primary"},
    ]
    assert provider_manager_for_app(app).active_leases_by_generation() == {}
