"""Log one final inference outcome after HTTP delivery and owned cleanup."""

import asyncio
import codecs
from time import monotonic

from loguru import logger
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from free_claude_code.core.anthropic.sse import SSEEvent
from free_claude_code.core.anthropic.streaming.decoder import AnthropicSSEDecoder
from free_claude_code.core.request_outcomes import (
    RequestOutcome,
    current_request_outcome,
    record_request_exception,
    record_request_failure,
    record_request_state,
)
from free_claude_code.core.text import text_or

from .generation_paths import generation_api
from .request_ids import extract_fcc_launch_id, new_request_id
from .session_health import SessionHealthRegistry

_FAILURE_EVENTS = frozenset({"error", "response.error", "response.failed"})


def _observe_event(event: SSEEvent) -> None:
    kind = text_or(event.event, event.data.get("type"))
    if not bool(kind) and "error" in event.data:
        kind = "error"
    if not isinstance(kind, str) or kind not in _FAILURE_EVENTS:
        return
    response = event.data.get("response")
    payload = response if isinstance(response, dict) else event.data
    error = payload.get("error")
    error = error if isinstance(error, dict) else payload
    reason = error.get("code")
    if not bool(reason):
        reason = error.get("type")
    record_request_failure(reason if isinstance(reason, str) else kind)


class RequestOutcomeMiddleware:
    """Observe inference delivery without changing its body or control flow."""

    def __init__(
        self,
        app: ASGIApp,
        session_registry: SessionHealthRegistry | None = None,
    ) -> None:
        self._app = app
        self._session_registry = session_registry

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path: str = scope.get("path", "")
        if (
            scope["type"] != "http"
            or scope.get("method") != "POST"
            or generation_api(path) is None
        ):
            await self._app(scope, receive, send)
            return

        started = monotonic()
        launch_id = extract_fcc_launch_id(Headers(scope=scope))
        request_id = new_request_id()
        registry = self._session_registry
        if registry is not None and launch_id is not None:
            registry.begin_request(launch_id, request_id)
        outcome = RequestOutcome(
            on_route=(
                lambda provider, model: (
                    registry.update_route(launch_id, request_id, provider, model)
                    if registry is not None and launch_id is not None
                    else None
                )
            ),
            on_failure=(
                lambda reason: (
                    registry.update_state(launch_id, request_id, "error")
                    if registry is not None and launch_id is not None
                    else None
                )
            ),
            on_state=(
                lambda state: (
                    registry.update_state(launch_id, request_id, state)
                    if registry is not None and launch_id is not None
                    else None
                )
            ),
        )
        status_code: int | None = None
        completed = disconnected = cancelled = False
        decoder: AnthropicSSEDecoder | None = None
        text_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        response_body_chunks = 0
        response_body_bytes = 0
        response_send_wait_ms = 0.0
        response_send_max_ms = 0.0
        response_chunk_gap_max_ms = 0.0
        time_to_first_body_ms: float | None = None
        last_body_send_completed_at: float | None = None

        async def receive_observed() -> Message:
            nonlocal disconnected
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
            return message

        async def send_observed(message: Message) -> None:
            nonlocal status_code, completed, decoder, disconnected
            nonlocal response_body_chunks, response_body_bytes
            nonlocal response_send_wait_ms, response_send_max_ms
            nonlocal response_chunk_gap_max_ms, time_to_first_body_ms
            nonlocal last_body_send_completed_at
            message_type = message.get("type")
            body_message = (
                isinstance(message_type, str) and message_type == "http.response.body"
            )
            body_value = message.get("body")
            body = body_value if isinstance(body_value, bytes) else b""
            send_started = monotonic() if body_message else None
            if body:
                response_body_chunks += 1
                response_body_bytes += len(body)
                if time_to_first_body_ms is None and send_started is not None:
                    time_to_first_body_ms = round((send_started - started) * 1000, 2)
                if last_body_send_completed_at is not None and send_started is not None:
                    response_chunk_gap_max_ms = max(
                        response_chunk_gap_max_ms,
                        (send_started - last_body_send_completed_at) * 1000,
                    )
            try:
                await send(message)
            except OSError:
                disconnected = True
                raise
            finally:
                if send_started is not None:
                    send_completed_at = monotonic()
                    send_wait_ms = (send_completed_at - send_started) * 1000
                    response_send_wait_ms += send_wait_ms
                    response_send_max_ms = max(response_send_max_ms, send_wait_ms)
                    if body:
                        last_body_send_completed_at = send_completed_at
            if message["type"] == "http.response.start":
                status_code = message["status"]
                raw_headers: list[tuple[bytes, bytes]] = message.get("headers", [])
                if (
                    Headers(raw=raw_headers)
                    .get("content-type", "")
                    .startswith("text/event-stream")
                ):
                    record_request_state("streaming")
                    decoder = AnthropicSSEDecoder(
                        event_names=None
                        if generation_api(path) == "gemini"
                        else _FAILURE_EVENTS
                    )
            elif message["type"] == "http.response.body":
                more_body: bool = message.get("more_body", False)
                completed = not more_body
                if decoder is not None:
                    body: bytes = message.get("body", b"")
                    text = text_decoder.decode(body, final=completed)
                    for event in decoder.feed(text):
                        _observe_event(event)
                    if completed:
                        for event in decoder.finish():
                            _observe_event(event)

        token = current_request_outcome.set(outcome)
        try:
            await self._app(scope, receive_observed, send_observed)
        except asyncio.CancelledError:
            cancelled = True
            raise
        except BaseException as error:
            if not disconnected:
                record_request_exception(error)
                if status_code is None:
                    status_code = 500
            raise
        finally:
            current_request_outcome.reset(token)
            reason = outcome.failure_reason
            if reason is not None or (status_code is not None and status_code >= 400):
                result = "failure"
                reason = reason if reason not in (None, "") else f"http_{status_code}"
            elif (cancelled or disconnected) and not completed:
                result = "cancelled"
            elif not completed:
                result, reason = "failure", "incomplete_response"
            else:
                result = "success"
            if registry is not None and launch_id is not None:
                registry.finish_request(
                    launch_id,
                    request_id,
                    result=result,
                    failure_reason=reason,
                )
            logger.bind(
                event="request.completed",
                wire_api=generation_api(path),
                provider_id=outcome.provider_id,
                model=outcome.model,
                status_code=status_code,
                outcome=result,
                duration_ms=round((monotonic() - started) * 1000, 2),
                failure_reason=reason,
                response_body_chunks=response_body_chunks,
                response_body_bytes=response_body_bytes,
                response_send_wait_ms=round(response_send_wait_ms, 2),
                response_send_max_ms=round(response_send_max_ms, 2),
                response_chunk_gap_max_ms=round(response_chunk_gap_max_ms, 2),
                time_to_first_body_ms=time_to_first_body_ms,
            ).info("Inference request {}", result)
