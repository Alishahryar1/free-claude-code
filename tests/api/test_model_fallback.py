"""Public model-fallback contracts across both wire APIs."""

import asyncio
from collections.abc import AsyncIterator
from typing import override
from unittest.mock import patch

import httpx
import pytest

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.application.ports import ProviderCall
from free_claude_code.config.model_refs import ModelFallback
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic import MessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.anthropic.streaming import format_sse_event
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.stream_output import StreamOutput
from tests.api.model_fallback_support import (
    ControlledFallbackProvider,
    execution_failure,
    fallback_client,
    messages_payload,
    responses_created_event,
    responses_payload,
    text_stream,
)
from tests.api.support import create_test_app, local_admin_client
from tests.wire_payload import object_payload, response_object


def test_messages_fallback_emits_one_lifecycle_with_original_model() -> None:
    primary = ControlledFallbackProvider(
        failure=execution_failure("primary overloaded")
    )
    fallback = ControlledFallbackProvider(text="fallback worked")

    with fallback_client(primary, fallback) as client:
        response = client.post("/v1/messages", json=messages_payload(stream=True))

    assert response.status_code == 200
    events = parse_sse_text(response.text)
    event_names = [event.event for event in events]
    assert event_names.count("message_start") == 1
    assert event_names.count("message_stop") == 1
    assert "fallback worked" in response.text
    assert "primary overloaded" not in response.text
    assert fallback.stream_models == ["fallback-model"]
    assert fallback.response_models == ["nvidia_nim/primary-model"]
    assert primary.close_calls == fallback.close_calls == 1


def test_responses_fallback_emits_one_stable_response_lifecycle() -> None:
    primary = ControlledFallbackProvider(
        failure=execution_failure("primary overloaded")
    )
    fallback = ControlledFallbackProvider(text="fallback worked")

    with fallback_client(primary, fallback) as client:
        response = client.post("/v1/responses", json=responses_payload())

    assert response.status_code == 200
    events = parse_sse_text(response.text)
    names = [event.event for event in events]
    assert names.count("response.created") == 1
    assert names.count("response.completed") == 1
    assert "response.failed" not in names
    response_ids = {
        event.data["response"]["id"]
        for event in events
        if isinstance(event.data.get("response"), dict)
    }
    assert len(response_ids) == 1
    assert "fallback worked" in response.text


@pytest.mark.parametrize(
    ("path", "payload"),
    (
        ("/v1/messages", messages_payload(stream=True)),
        ("/v1/responses", responses_payload()),
    ),
)
@pytest.mark.parametrize(
    "failure",
    (
        ExecutionFailure(
            kind=FailureKind.PERMISSION,
            status_code=403,
            message="primary quota exhausted",
            retryable=False,
        ),
        ExecutionFailure(
            kind=FailureKind.CONTEXT_WINDOW_EXCEEDED,
            status_code=400,
            message="primary context exhausted",
            retryable=False,
        ),
    ),
    ids=["permission", "context_window"],
)
def test_nonretryable_provider_failure_uses_fallback_before_output(
    path: str,
    payload: JsonObject,
    failure: ExecutionFailure,
) -> None:
    primary = ControlledFallbackProvider(failure=failure)
    fallback = ControlledFallbackProvider(text="fallback worked")

    with fallback_client(primary, fallback) as client:
        response = client.post(path, json=payload)

    assert response.status_code == 200
    assert "fallback worked" in response.text
    assert failure.message not in response.text
    assert primary.close_calls == fallback.close_calls == 1


@pytest.mark.parametrize(
    ("path", "payload"),
    (
        ("/v1/messages", messages_payload(stream=True)),
        ("/v1/responses", responses_payload()),
    ),
)
def test_final_failure_uses_last_candidate_typed_error(
    path: str,
    payload: JsonObject,
) -> None:
    primary = ControlledFallbackProvider(
        failure=execution_failure("primary overloaded")
    )
    final_failure = ExecutionFailure(
        kind=FailureKind.RATE_LIMIT,
        status_code=429,
        message="fallback rate limited",
        retryable=True,
    )
    fallback = ControlledFallbackProvider(failure=final_failure)

    with fallback_client(primary, fallback) as client:
        response = client.post(path, json=payload)

    assert response.status_code == 429
    assert response.headers["x-should-retry"] == "false"
    payload = response.json()
    assert object_payload(payload["error"])["type"] == "rate_limit_error"
    assert object_payload(payload["error"])["message"] == "fallback rate limited"
    assert "primary overloaded" not in response.text


@pytest.mark.parametrize(
    ("path", "payload"),
    (
        ("/v1/messages", messages_payload(stream=True)),
        ("/v1/responses", responses_payload()),
    ),
)
def test_lazy_fallback_validation_error_remains_ordinary(
    path: str,
    payload: JsonObject,
) -> None:
    primary = ControlledFallbackProvider(
        failure=execution_failure("primary overloaded")
    )
    fallback = ControlledFallbackProvider(
        validation_error=InvalidRequestError("fallback configuration is invalid")
    )

    with fallback_client(primary, fallback) as client:
        response = client.post(path, json=payload)

    assert response.status_code == 400
    assert "x-should-retry" not in response.headers
    payload = response.json()
    assert object_payload(payload["error"])["type"] == "invalid_request_error"
    assert (
        object_payload(payload["error"])["message"]
        == "fallback configuration is invalid"
    )
    assert fallback.stream_models == []


def test_metadata_only_messages_failure_can_open_fallback() -> None:
    first = format_sse_event(
        "message_start",
        {"type": "message_start", "message": {}},
    )
    primary = ControlledFallbackProvider(
        chunks_before_failure=(first,),
        failure=execution_failure("primary failed after start"),
    )
    fallback = ControlledFallbackProvider(text="must not run")

    with fallback_client(primary, fallback) as client:
        response = client.post("/v1/messages", json=messages_payload(stream=True))

    assert response.status_code == 200
    events = parse_sse_text(response.text)
    assert events[-1].event == "message_stop"
    assert fallback.stream_models == ["fallback-model"]


def test_postframe_failure_never_opens_fallback_for_responses() -> None:
    first = responses_created_event(model="nvidia_nim/primary-model")
    primary = ControlledFallbackProvider(
        responses_chunks_before_failure=(first,),
        failure=execution_failure("primary failed after start"),
    )
    fallback = ControlledFallbackProvider(text="must not run")

    with fallback_client(primary, fallback) as client:
        response = client.post("/v1/responses", json=responses_payload())

    assert response.status_code == 200
    events = parse_sse_text(response.text)
    assert [event.event for event in events] == [
        "response.created",
        "response.failed",
    ]
    assert fallback.stream_models == []


def test_nonstreaming_partial_failure_discards_draft_before_fallback() -> None:
    partial_text = "PARTIAL_ASSISTANT_OUTPUT"
    partial = text_stream(partial_text, model="nvidia_nim/primary-model")[:3]
    primary = ControlledFallbackProvider(
        chunks_before_failure=tuple(partial),
        failure=execution_failure("primary stream failed"),
    )
    fallback = ControlledFallbackProvider(text="must not run")

    with fallback_client(primary, fallback) as client:
        response = client.post("/v1/messages", json=messages_payload(stream=False))

    assert response.status_code == 200
    assert partial_text not in response.text
    assert fallback.stream_models == ["fallback-model"]


class _HeldFallback(ControlledFallbackProvider):
    """Keep the first response open after its first text."""

    def __init__(self) -> None:
        super().__init__(text="fallback worked")
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    @override
    async def stream_messages(
        self, request: MessagesRequest, call: ProviderCall
    ) -> AsyncIterator[StreamOutput]:
        held = not self.started.is_set()
        async for chunk in super().stream_messages(request, call):
            yield chunk
            if held and "text_delta" in chunk.frames[0]:
                self.started.set()
                await self.release.wait()


@pytest.mark.asyncio
async def test_admin_status_shows_a_newer_fallback_while_an_older_one_streams() -> None:
    primary = ControlledFallbackProvider(failure=execution_failure("overloaded"))
    fallback = _HeldFallback()
    app = create_test_app(
        Settings(
            model="nvidia_nim/primary-model",
            model_fallbacks=(ModelFallback(model="groq/fallback-model"),),
        )
    )

    async def resolve(
        provider_id: str, _api_key_number: int, *, lease: object
    ) -> ControlledFallbackProvider:
        return {"nvidia_nim": primary, "groq": fallback}[provider_id]

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=("127.0.0.1", 50000)),
        base_url="http://127.0.0.1",
    ) as client:

        async def last_fallback() -> JsonValue:
            status = response_object(await client.get("/admin/api/status"))
            return status["last_fallback"]

        async def send() -> str:
            response = await client.post(
                "/v1/messages", json=messages_payload(stream=True)
            )
            assert response.status_code == 200
            return response.headers["request-id"]

        with patch("free_claude_code.api.routes.resolve_provider", resolve):
            assert await last_fallback() is None
            older = asyncio.create_task(send())
            try:
                async with asyncio.timeout(30):
                    await fallback.started.wait()
                    first = object_payload(await last_fallback())
                    newer_id = await send()
                    second = object_payload(await last_fallback())
            finally:
                fallback.release.set()
                older_id = await older
        assert first["request_id"] == older_id
        assert second["request_id"] == newer_id
        assert object_payload(await last_fallback()) == second


@pytest.mark.parametrize(
    ("stream", "frames_before_failure", "answered"),
    [
        (True, 0, False),
        (True, 1, False),
        (True, 3, True),
        (True, None, True),
        (False, 1, False),
        (False, 3, False),
        (False, None, True),
    ],
    ids=[
        "stream-silent",
        "stream-start-only",
        "stream-cut-after-text",
        "stream-complete",
        "collected-start-only",
        "collected-cut-after-text",
        "collected-complete",
    ],
)
def test_admin_status_records_only_a_fallback_that_answered(
    stream: bool, frames_before_failure: int | None, answered: bool
) -> None:
    primary = ControlledFallbackProvider(failure=execution_failure("overloaded"))
    frames = text_stream("partial", model="nvidia_nim/primary-model")
    fallback = (
        ControlledFallbackProvider(text="fallback worked")
        if frames_before_failure is None
        else ControlledFallbackProvider(
            chunks_before_failure=tuple(frames[:frames_before_failure]),
            failure=execution_failure("overloaded"),
        )
    )
    with fallback_client(primary, fallback) as client:
        response = client.post("/v1/messages", json=messages_payload(stream=stream))
        status = response_object(
            local_admin_client(client.app).get("/admin/api/status")
        )
    assert fallback.stream_models == ["fallback-model"]
    last = status["last_fallback"]
    if answered:
        assert object_payload(last)["request_id"] == response.headers["request-id"]
    else:
        assert last is None
