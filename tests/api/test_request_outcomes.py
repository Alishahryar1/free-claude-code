"""Final inference outcomes include failures hidden inside HTTP 200 streams."""

import asyncio
import json
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from starlette.types import Message, Receive, Scope, Send

from free_claude_code.api.request_ids import RequestCorrelationMiddleware
from free_claude_code.api.request_outcomes import RequestOutcomeMiddleware
from free_claude_code.config.model_refs import ModelFallback
from free_claude_code.config.settings import Settings
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.request_outcomes import (
    LastFallback,
    RequestOutcome,
    current_request_outcome,
    publish_pending_fallback,
    record_request_fallback,
    record_request_route,
)
from free_claude_code.core.stream_output import StreamOutput
from tests.api.asgi_support import http_scope
from tests.api.support import create_test_app
from tests.wire_payload import object_payload, string_payload

if TYPE_CHECKING:
    from loguru import Record


class OutcomeProvider:
    def __init__(self, result: str):
        self.result = result
        self.started = asyncio.Event()

    async def stream_messages(
        self, request: object, call: object
    ) -> AsyncIterator[StreamOutput]:
        async for chunk in self._stream("messages"):
            yield chunk

    async def stream_responses(
        self, request: object, call: object
    ) -> AsyncIterator[StreamOutput]:
        async for chunk in self._stream("responses"):
            yield chunk

    async def _stream(self, wire_api: str) -> AsyncIterator[StreamOutput]:
        failure = ExecutionFailure(
            FailureKind.RATE_LIMIT, 429, "private error text", True
        )
        if self.result == "wait_before_start":
            self.started.set()
            await asyncio.Event().wait()
        if self.result == "pre_start":
            raise failure
        if wire_api == "responses":
            yield StreamOutput(
                (
                    'event: response.created\ndata: {"type":"response.created","response":{"id":"resp_test","object":"response","status":"in_progress","output":[]}}\n\n',
                )
            )
        else:
            yield StreamOutput(
                (
                    'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_test","type":"message","role":"assistant","content":[]}}\n\n',
                )
            )
        if self.result == "exception":
            raise failure
        if self.result == "wait_after_start":
            self.started.set()
            await asyncio.Event().wait()
        if self.result == "wire_error":
            event = "error" if wire_api == "messages" else "response.failed"
            data = {"type": event, "error": {"type": "rate_limit_error"}}
            if wire_api == "responses":
                data = {
                    "type": event,
                    "response": {"status": "failed", "error": data["error"]},
                }
            frame = f"event: {event}\ndata: {json.dumps(data)}\n\n"
            # Framing must work even when a wire event is split between chunks.
            yield StreamOutput((frame[:12], frame[12:]))
        elif wire_api == "responses":
            yield StreamOutput(
                (
                    'event: response.completed\ndata: {"type":"response.completed","response":{"id":"resp_test","status":"completed","output":[]}}\n\n',
                )
            )
        else:
            yield StreamOutput(
                (
                    'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"}}\n\n',
                )
            )
            yield StreamOutput(
                ('event: message_stop\ndata: {"type":"message_stop"}\n\n',)
            )


@pytest.mark.parametrize("wire_api", ["messages", "responses"])
@pytest.mark.parametrize("result", ["success", "pre_start", "exception", "wire_error"])
def test_one_final_outcome_for_streamed_inference(
    outcomes: list[Record], wire_api: str, result: str
) -> None:
    payload: JsonObject = {"model": "nvidia_nim/test-model", "stream": True}
    if wire_api == "messages":
        payload.update(
            max_tokens=64, messages=[{"role": "user", "content": "private input"}]
        )
    else:
        payload["input"] = "private input"
    with (
        patch(
            "free_claude_code.api.routes.resolve_provider",
            return_value=OutcomeProvider(result),
        ),
        TestClient(create_test_app(Settings())) as client,
    ):
        response = client.post(f"/v1/{wire_api}", json=payload)
    assert response.status_code == (429 if result == "pre_start" else 200)
    assert len(outcomes) == 1
    record = outcomes[0]
    fields = record["extra"]
    assert record["level"].name == "INFO"
    assert fields["request_id"] == response.headers["request-id"]
    assert fields["provider_id"] == "nvidia_nim"
    assert fields["model"] == "test-model"
    assert fields["wire_api"] == wire_api
    assert fields["status_code"] == response.status_code
    assert fields["outcome"] == ("success" if result == "success" else "failure")
    assert fields["duration_ms"] >= 0
    assert (
        fields["failure_reason"]
        == {
            "success": None,
            "pre_start": "rate_limit",
            "exception": "rate_limit",
            "wire_error": "rate_limit_error",
        }[result]
    )
    assert "private input" not in str(record)
    assert "private error text" not in str(record)


def test_fallback_records_selected_provider_without_logging_failed_attempt(
    outcomes: list[Record],
) -> None:
    settings = Settings(
        model_fallbacks=[ModelFallback(model="open_router/fallback-model")]
    )
    providers = {
        "nvidia_nim": OutcomeProvider("pre_start"),
        "open_router": OutcomeProvider("success"),
    }

    def resolve_provider_2(
        name: str, _api_key_number: int, **kwargs: object
    ) -> OutcomeProvider:
        return providers[name]

    with (
        patch(
            "free_claude_code.api.routes.resolve_provider",
            side_effect=resolve_provider_2,
        ),
        TestClient(create_test_app(settings)) as client,
    ):
        response = client.post(
            "/v1/messages",
            json={
                "model": "nvidia_nim/test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": True,
            },
        )
    assert response.status_code == 200
    assert len(outcomes) == 1
    fields = outcomes[0]["extra"]
    assert (
        fields["provider_id"],
        fields["model"],
        fields["outcome"],
        fields["failure_reason"],
    ) == (
        "open_router",
        "fallback-model",
        "success",
        None,
    )


@pytest.mark.parametrize("result", ["success", "exception", "wire_error"])
def test_non_streaming_messages_have_one_outcome(
    outcomes: list[Record], result: str
) -> None:
    with (
        patch(
            "free_claude_code.api.routes.resolve_provider",
            return_value=OutcomeProvider(result),
        ),
        TestClient(create_test_app(Settings())) as client,
        patch(
            "free_claude_code.api.request_outcomes.monotonic", side_effect=[10.0, 12.5]
        ),
    ):
        response = client.post(
            "/v1/messages",
            json={
                "model": "nvidia_nim/test-model",
                "messages": [{"role": "user", "content": "Hello"}],
                "stream": False,
            },
        )
    assert response.status_code == (200 if result == "success" else 429)
    assert len(outcomes) == 1
    assert outcomes[0]["extra"]["duration_ms"] == 2500
    assert outcomes[0]["extra"]["outcome"] == (
        "success" if result == "success" else "failure"
    )


@pytest.mark.parametrize(
    "payload,status,reason",
    [
        ({}, 422, "http_422"),
        (
            {"model": "nvidia_nim/test-model", "input": "hello", "stream": False},
            400,
            "invalid_request",
        ),
    ],
)
def test_rejections_before_execution_are_recorded(
    outcomes: list[Record], payload: JsonObject, status: int, reason: str
) -> None:
    with TestClient(create_test_app(Settings())) as client:
        response = client.post("/v1/responses", json=payload)
    assert response.status_code == status
    assert len(outcomes) == 1
    fields = outcomes[0]["extra"]
    assert fields["outcome"] == "failure"
    assert fields["failure_reason"] == reason
    assert fields["provider_id"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize("wire_api", ["messages", "responses"])
@pytest.mark.parametrize("stage", ["wait_before_start", "wait_after_start"])
async def test_disconnect_logs_cancellation_after_cleanup(
    outcomes: list[Record], wire_api: str, stage: str
) -> None:
    provider = OutcomeProvider(stage)
    frames = asyncio.Queue()
    payload: JsonObject = {"model": "nvidia_nim/test-model", "stream": True}
    payload.update(
        {"messages": [{"role": "user", "content": "hello"}]}
        if wire_api == "messages"
        else {"input": "hello"}
    )
    await frames.put({"type": "http.request", "body": json.dumps(payload).encode()})
    sent = []

    async def send(message: Message) -> None:
        sent.append(message)

    with patch("free_claude_code.api.routes.resolve_provider", return_value=provider):
        app = create_test_app(Settings())
        scope = http_scope(f"/v1/{wire_api}")
        scope["headers"] = [(b"content-type", b"application/json")]
        task = asyncio.create_task(app(scope, frames.get, send))
        try:
            async with asyncio.timeout(5):
                await provider.started.wait()
                assert outcomes == []
                await frames.put({"type": "http.disconnect"})
                await task
        finally:
            _ = task.cancel()
            await asyncio.gather(task, return_exceptions=True)
    assert len(outcomes) == 1
    fields = outcomes[0]["extra"]
    assert fields["outcome"] == "cancelled"
    assert fields["status_code"] == (200 if stage == "wait_after_start" else None)
    assert fields["provider_id"] == "nvidia_nim"
    assert current_request_outcome.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "path,method",
    [
        ("/health", "GET"),
        ("/v1/models", "GET"),
        ("/admin/api/status", "GET"),
        ("/v1/messages/count_tokens", "POST"),
        ("/v1/messages", "OPTIONS"),
    ],
)
async def test_other_endpoints_do_not_emit_inference_outcomes(
    outcomes: list[Record], path: str, method: str
) -> None:
    async def app(scope: object, receive: object, send: Send) -> None:
        assert current_request_outcome.get() is None
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": b"{}"})

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def send(message: object) -> None:
        pass

    await RequestOutcomeMiddleware(app)(http_scope(path, method=method), receive, send)
    assert outcomes == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "ending", ["send_failure", "late_disconnect", "exception", "cancelled"]
)
async def test_delivery_outcomes_preserve_control_flow(
    outcomes: list[Record], ending: str
) -> None:
    async def app(scope: object, receive: Receive, send: Send) -> None:
        if ending == "exception":
            raise ValueError("private exception message")
        if ending == "cancelled":
            raise asyncio.CancelledError()
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": b"{}"})
        await receive()

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        if ending == "send_failure" and message["type"] == "http.response.body":
            raise OSError("connection closed")

    middleware = RequestCorrelationMiddleware(RequestOutcomeMiddleware(app))
    if ending == "late_disconnect":
        await middleware(http_scope(), receive, send)
    else:
        with pytest.raises(
            {
                "exception": ValueError,
                "cancelled": asyncio.CancelledError,
                "send_failure": OSError,
            }[ending]
        ):
            await middleware(http_scope(), receive, send)
    assert len(outcomes) == 1
    fields = outcomes[0]["extra"]
    assert (
        fields["outcome"]
        == {
            "send_failure": "cancelled",
            "late_disconnect": "success",
            "exception": "failure",
            "cancelled": "cancelled",
        }[ending]
    )
    assert fields["failure_reason"] == ("ValueError" if ending == "exception" else None)
    assert "private exception message" not in str(outcomes)
    assert current_request_outcome.get() is None


@pytest.mark.asyncio
@pytest.mark.parametrize("event_header", ["event: error\r\n", ""])
async def test_wire_observation_preserves_split_utf8_body(
    outcomes: list[Record], event_header: str
) -> None:
    frame = (
        event_header
        + 'data: {"type":"error","error":{"type":"api_error","message":"☃"}}\r\n\r\n'
    ).encode()
    chunks = [frame[index : index + 2] for index in range(0, len(frame), 2)]
    sent = []

    async def app(scope: object, receive: object, send: Send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        for chunk in chunks:
            await send({"type": "http.response.body", "body": chunk, "more_body": True})
        await send({"type": "http.response.body", "body": b""})

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def send(message: Message) -> None:
        sent.append(message)

    await RequestCorrelationMiddleware(RequestOutcomeMiddleware(app))(
        http_scope(), receive, send
    )
    assert b"".join(message.get("body", b"") for message in sent) == frame
    assert len(outcomes) == 1
    assert outcomes[0]["extra"]["outcome"] == "failure"
    assert outcomes[0]["extra"]["failure_reason"] == "api_error"
    assert "☃" not in str(outcomes)


@pytest.mark.asyncio
async def test_successful_named_events_skip_json_decoding(
    outcomes: list[Record],
) -> None:
    frame = (
        b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hello"}\n\n'
        b'event: response.completed\ndata: {"type":"response.completed","response":{"output":[]}}\n\n'
    )

    async def app(scope: object, receive: object, send: Send) -> None:
        await send(
            {
                "type": "http.response.start",
                "status": 200,
                "headers": [(b"content-type", b"text/event-stream")],
            }
        )
        await send({"type": "http.response.body", "body": frame})

    async def receive() -> Message:
        return {"type": "http.disconnect"}

    async def send(message: object) -> None:
        pass

    with patch(
        "free_claude_code.core.anthropic.sse.json.loads", wraps=json.loads
    ) as loads:
        await RequestCorrelationMiddleware(RequestOutcomeMiddleware(app))(
            http_scope("/v1/responses"), receive, send
        )
    loads.assert_not_called()
    assert len(outcomes) == 1
    assert outcomes[0]["extra"]["outcome"] == "success"


@pytest.mark.asyncio
async def test_overlapping_requests_keep_separate_outcomes(
    outcomes: list[Record],
) -> None:
    ready = asyncio.Event()
    count = 0

    async def app(scope: Scope, receive: object, send: Send) -> None:
        nonlocal count
        query_string: bytes = scope["query_string"]
        name = query_string.decode()
        record_request_route(name, f"{name}-model")
        count += 1
        if count == 2:
            ready.set()
        await ready.wait()
        await send({"type": "http.response.start", "status": 200})
        await send({"type": "http.response.body", "body": b"{}"})

    async def receive() -> Message:
        await asyncio.Event().wait()
        return {"type": "http.disconnect"}

    async def send(message: object) -> None:
        pass

    middleware = RequestCorrelationMiddleware(RequestOutcomeMiddleware(app))
    scopes = [http_scope(), http_scope()]
    for scope, name in zip(scopes, [b"first", b"second"], strict=True):
        scope["query_string"] = name
    async with asyncio.timeout(5):
        await asyncio.gather(*(middleware(scope, receive, send) for scope in scopes))
    assert len(outcomes) == 2
    assert {
        (row["extra"]["provider_id"], row["extra"]["model"]) for row in outcomes
    } == {
        ("first", "first-model"),
        ("second", "second-model"),
    }
    assert len({row["extra"]["request_id"] for row in outcomes}) == 2
    assert current_request_outcome.get() is None


def test_late_pending_fallback_never_shows_an_earlier_time() -> None:
    slot = LastFallback()
    pending = RequestOutcome(last_fallback=slot)
    newer = RequestOutcome(last_fallback=slot)
    times = iter(datetime(2026, 1, 2, 3, minute, tzinfo=UTC) for minute in range(3))

    def now(_zone: object) -> datetime:
        return next(times)

    clock = SimpleNamespace(now=now)

    def shown() -> tuple[str, str]:
        last = object_payload(slot.snapshot)
        return string_payload(last["time"]), string_payload(last["request_id"])

    with patch("free_claude_code.core.request_outcomes.datetime", clock):
        for outcome, answered in ((pending, False), (newer, True)):
            token = current_request_outcome.set(outcome)
            record_request_fallback(
                request_id="req_newer" if answered else "req_pending",
                from_model="a/one",
                from_key_number=1,
                to_model="b/two",
                to_key_number=1,
                answered=answered,
            )
            current_request_outcome.reset(token)
        newer_time, request_id = shown()
        assert request_id == "req_newer"
        publish_pending_fallback(pending)
    late_time, request_id = shown()
    assert request_id == "req_pending"
    assert late_time > newer_time
