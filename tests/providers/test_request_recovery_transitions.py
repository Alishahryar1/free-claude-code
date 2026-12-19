"""Recovery state survives transitions across the real upstream transports."""

import asyncio
import json
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import override
from unittest.mock import patch

import httpx
import httpx2
import pytest
from openai import AsyncOpenAI
from starlette.responses import StreamingResponse

from free_claude_code.api.response_streams import (
    anthropic_sse_streaming_response,
    openai_responses_sse_streaming_response,
)
from free_claude_code.application.response_collection import (
    WireProtocol,
    collect_response,
)
from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.json_types import JsonObject, JsonValue
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.core.trace import TraceFields
from free_claude_code.providers.admission import (
    ProviderAdmissionController,
    ProviderOperationKind,
)
from free_claude_code.providers.anthropic_messages.transport import (
    AnthropicMessagesTransport,
)
from free_claude_code.providers.endpoint_types import HttpEndpoint
from free_claude_code.providers.openai_chat import (
    NamedEffortReasoning,
    OpenAIChatProfile,
    OpenAIChatProvider,
    OpenAIChatRequestPolicy,
    OpenAIChatTransport,
)
from free_claude_code.providers.openai_responses import OpenAIResponsesTransport
from tests.api.asgi_support import json_error, serve_response
from tests.api.test_hidden_stream_retries import delivered
from tests.assertions import cancel_and_assert_cancelled
from tests.provider_calls import provider_call
from tests.providers.admission_support import trace_events
from tests.providers.history_support import events_for
from tests.providers.messages_support import messages_events, messages_transport
from tests.providers.support import make_provider_config
from tests.wire_payload import (
    array_payload,
    decode_object,
    object_array,
    object_payload,
    string_payload,
)


class Endpoint:
    def __init__(self) -> None:
        self.calls: list[bool] = []
        self.token = "original"

    async def endpoint(self, *, force_refresh: bool = False) -> HttpEndpoint:
        self.calls.append(force_refresh)
        if force_refresh:
            self.token = "fresh"
        return HttpEndpoint("https://provider.invalid/v1/", {}, self.token)


class Wire(httpx.AsyncByteStream, httpx2.AsyncByteStream):
    def __init__(self, content: bytes) -> None:
        self.content = content
        self.close_calls = 0

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        yield self.content

    @override
    async def aclose(self) -> None:
        self.close_calls += 1


@asynccontextmanager
async def _transport(
    protocol: str,
    responder: Callable[[int], tuple[int, JsonValue]],
    *,
    endpoint: Endpoint | None = None,
) -> AsyncGenerator[
    tuple[
        AnthropicMessagesTransport | OpenAIChatTransport | OpenAIResponsesTransport,
        Endpoint,
        list[JsonObject],
        list[Wire],
        ProviderAdmissionController,
    ]
]:
    endpoint = endpoint if endpoint is not None else Endpoint()
    bodies: list[JsonObject] = []
    wires: list[Wire] = []
    admission = ProviderAdmissionController(
        provider_name="TEST",
        rate_limit=1_000_000,
        rate_window=1,
        max_concurrency=1,
        max_attempts=5,
        base_delay=0,
        max_delay=0,
        jitter=0,
    )

    def scripted_reply(request_content: bytes) -> tuple[int, dict[str, str], Wire]:
        bodies.append(decode_object(request_content))
        status, payload = responder(len(bodies))
        if status == 200:
            content = "".join(
                (
                    f"event: {object_payload(event)['type']}\n"
                    if protocol == "messages"
                    else ""
                )
                + f"data: {json.dumps(event)}\n\n"
                for event in object_array(payload)
            )
            content_type = "text/event-stream"
        else:
            content = json.dumps({"error": payload})
            content_type = "application/json"
        wire = Wire(content.encode())
        wires.append(wire)
        return status, {"content-type": content_type}, wire

    def messages_reply(request: httpx.Request) -> httpx.Response:
        status, headers, wire = scripted_reply(request.content)
        return httpx.Response(status, headers=headers, stream=wire)

    def openai_reply(request: httpx2.Request) -> httpx2.Response:
        status, headers, wire = scripted_reply(request.content)
        return httpx2.Response(status, headers=headers, stream=wire)

    chat_provider: OpenAIChatProvider | None = None
    if protocol == "messages":
        client = httpx.AsyncClient(transport=httpx.MockTransport(messages_reply))
        provider = messages_transport(client, admission)
    else:
        pool = httpx2.MockTransport(openai_reply)
        client = AsyncOpenAI(
            api_key="unused",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=pool),
        )
        if protocol == "responses":
            provider = OpenAIResponsesTransport(
                client=client,
                admission=admission,
                provider_name="TEST",
                read_timeout_s=3,
                log_raw_sse_events=False,
                endpoint_transport=pool,
            )
        else:
            chat_provider = OpenAIChatProvider(
                make_provider_config(None, "https://provider.invalid/v1/"),
                profile=OpenAIChatProfile(
                    OpenAIChatRequestPolicy(
                        "TEST", ReasoningReplayMode.REASONING_CONTENT
                    ),
                    NamedEffortReasoning((), disabled_value="none"),
                    structured_reasoning_details=True,
                ),
                admission=admission,
                client=client,
                endpoint_transport=pool,
            )
            provider = chat_provider._chat
    try:
        yield provider, endpoint, bodies, wires, admission
    finally:
        if chat_provider is not None:
            await chat_provider.cleanup()
        if isinstance(client, httpx.AsyncClient):
            await client.aclose()
        else:
            await client.close()


def _request(protocol: str) -> MessagesRequest:
    block = (
        {"type": "thinking", "thinking": "previous", "signature": "opaque-original"}
        if protocol == "messages"
        else {"type": "redacted_thinking", "data": "opaque-original"}
    )
    return MessagesRequest.model_validate(
        {
            "model": "upstream",
            "messages": [
                {
                    "role": "assistant",
                    "content": [block, {"type": "text", "text": "17"}],
                },
                {"role": "user", "content": "continue"},
            ],
            "thinking": {"type": "disabled"},
        }
    )


def _stream(
    provider: AnthropicMessagesTransport
    | OpenAIChatTransport
    | OpenAIResponsesTransport,
    endpoint: Endpoint,
    request: MessagesRequest,
) -> AsyncIterator[StreamOutput]:
    if isinstance(provider, OpenAIResponsesTransport):
        return provider.stream_messages(
            request,
            provider_call(
                "public",
                request_id="recovery-transition",
                reasoning=ReasoningPolicy.prefer_off(),
                input_tokens=0,
            ),
            endpoint_context=endpoint,
        )
    return provider.stream_messages(
        request,
        provider_call(
            "public",
            request_id="recovery-transition",
            reasoning=ReasoningPolicy.prefer_off(),
        ),
        endpoint_context=endpoint,
    )


def _history_error(protocol: str) -> JsonObject:
    return {
        "type": "invalid_request_error",
        "code": "invalid_signature"
        if protocol == "messages"
        else "invalid_encrypted_content",
        "message": "invalid signature in thinking block",
    }


def _reasoning_error() -> JsonObject:
    return {
        "type": "invalid_request_error",
        "message": "Reasoning is mandatory and cannot be disabled.",
    }


def _partial(protocol: str, text: str = "") -> list[JsonObject]:
    if protocol == "messages":
        return messages_events(text)[:3] if text != "" else messages_events()[:1]
    if protocol == "responses":
        events = events_for(protocol)[:1]
        if text != "":
            events.append(
                {
                    "type": "response.output_text.delta",
                    "sequence_number": 1,
                    "item_id": "text",
                    "content_index": 0,
                    "output_index": 0,
                    "delta": text,
                    "logprobs": [],
                }
            )
        return events
    chunk = deepcopy(events_for("chat")[-1])
    array_payload(chunk["choices"])[0] = {
        "index": 0,
        "delta": {"content": text} if text != "" else {"role": "assistant"},
        "finish_reason": None,
    }
    return [chunk]


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "messages"])
@pytest.mark.parametrize(
    "wire,failure_kind",
    [
        ("messages", "authentication"),
        ("responses", "authentication"),
        ("messages", "history"),
        ("messages", "reasoning"),
    ],
)
@pytest.mark.parametrize("stopped,public", [(True, True), (False, True), (True, False)])
async def test_hidden_normal_stop_prevents_request_corrections(
    protocol: str,
    wire: WireProtocol,
    failure_kind: str,
    stopped: bool,
    public: bool,
    traces: list[TraceFields],
) -> None:
    error = (
        {
            "type": "authentication_error",
            "code": "invalid_api_key",
            "message": "expired",
        }
        if failure_kind == "authentication"
        else _history_error(protocol)
        if failure_kind == "history"
        else _reasoning_error()
    )
    events = _partial(protocol)
    if stopped:
        if protocol == "messages":
            events.append(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn"},
                    "usage": {"output_tokens": 0},
                }
            )
        else:
            terminal = deepcopy(events[0])
            object_array(terminal["choices"])[0].update(delta={}, finish_reason="stop")
            events.append(terminal)
    events.append({"type": "error", "error": error})

    def callback(ordinal: int) -> tuple[int, JsonValue]:
        return (200, events if ordinal == 1 else events_for(protocol))

    async with _transport(
        protocol,
        callback,
    ) as (provider, endpoint, bodies, wires, _):
        if wire == "messages":
            source = _stream(provider, endpoint, _request(protocol))
        else:
            assert isinstance(
                provider, (AnthropicMessagesTransport, OpenAIChatTransport)
            )
            source = provider.stream_responses(
                OpenAIResponsesRequest(model="upstream", input="continue"),
                provider_call("public", reasoning=ReasoningPolicy.prefer_off()),
                endpoint_context=endpoint,
            )
        if public:
            options = {"pre_start_error_response": json_error, "request_id": "stopped"}
            response = await (
                anthropic_sse_streaming_response(
                    source, pre_start_error_response=json_error, request_id="stopped"
                )
                if wire == "messages"
                else openai_responses_sse_streaming_response(
                    source, headers={}, **options
                )
            )
            if isinstance(response, StreamingResponse):
                sent = await serve_response(response)
                if stopped:
                    result = b"".join(
                        message.get("body", b"") for message in sent
                    ).decode()
                    assert string_payload(error["message"]) in result
                    assert parse_sse_text(result)[-1].event in {
                        "error",
                        "response.failed",
                    }
            elif stopped:
                assert response.status_code >= 400
                assert string_payload(error["message"]) in bytes(response.body).decode()
            else:
                assert isinstance(response, StreamingResponse)
        else:
            if stopped:
                with pytest.raises(ExecutionFailure):
                    await collect_response(source, protocol=wire)
            else:
                output = "".join(await collect_response(source, protocol=wire))
                assert parse_sse_text(output)[-1].event == (
                    "message_stop" if wire == "messages" else "response.completed"
                )
        calls = 1 if stopped else 2
        assert len(bodies) == calls
        assert all(item.close_calls == 1 for item in wires)
        assert trace_events(traces, "provider.recovery.opened") == []
        assert endpoint.calls == (
            [False, True]
            if calls == 2 and failure_kind == "authentication"
            else [False] * calls
        )
        if calls == 2:
            first, second = bodies
            if failure_kind == "authentication":
                assert first == second
            elif failure_kind == "history":
                assert "opaque-original" in json.dumps(first)
                assert "opaque-original" not in json.dumps(second)
            else:
                field = "thinking" if protocol == "messages" else "reasoning_effort"
                assert field in first and field not in second


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses", "messages"])
@pytest.mark.parametrize("exhausted", [False, True])
async def test_mixed_recovery_keeps_one_budget_and_correction_history(
    protocol: str, exhausted: bool
) -> None:
    def respond(ordinal: int) -> tuple[int, JsonValue]:
        if ordinal == 1:
            return 401, {"type": "authentication_error", "message": "expired"}
        if ordinal == 2:
            return 400, _history_error(protocol)
        if ordinal == 3:
            return 400, _reasoning_error()
        if ordinal == 4:
            return 200, _partial(protocol)
        if exhausted:
            return 503, {"type": "overloaded_error", "message": "unavailable"}
        return 200, events_for(protocol)

    request = _request(protocol)
    original = deepcopy(request.model_dump())
    async with _transport(protocol, respond) as (provider, endpoint, bodies, wires, _):
        with patch("free_claude_code.providers.admission.trace_event") as trace:
            if exhausted:
                with pytest.raises(ExecutionFailure):
                    _ = [event async for event in _stream(provider, endpoint, request)]
            else:
                output = await collect_response(
                    _stream(provider, endpoint, request), protocol="messages"
                )
                parsed = parse_sse_text("".join(output))
                assert sum(event.event == "message_start" for event in parsed) == 1
                assert sum(event.event == "message_stop" for event in parsed) == 1, (
                    parsed[-1]
                )
        starts = [
            call.kwargs
            for call in trace.call_args_list
            if call.kwargs.get("event") == "provider.attempt.started"
        ]
        assert len(starts) == 5
        assert len({start["execution_id"] for start in starts}) == 1
        assert endpoint.calls == [False, True, False, False, False]
        assert len(bodies) == 5 and bodies[0] == bodies[1]
        assert "opaque-original" in json.dumps(bodies[1])
        assert all("opaque-original" not in json.dumps(body) for body in bodies[2:])
        field = {
            "chat": "reasoning_effort",
            "responses": "reasoning",
            "messages": "thinking",
        }[protocol]
        assert field in bodies[2]
        assert all(field not in body for body in bodies[3:])
        assert all(wire.close_calls == 1 for wire in wires)
    assert request.model_dump() == original


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses", "messages"])
async def test_refresh_allowance_survives_an_intervening_correction(
    protocol: str,
) -> None:
    def respond(ordinal: int) -> tuple[int, JsonValue]:
        if ordinal == 2:
            return 400, _history_error(protocol)
        return 401, {"type": "authentication_error", "message": "expired"}

    async with _transport(protocol, respond) as (provider, endpoint, bodies, wires, _):
        with pytest.raises(ExecutionFailure) as failure:
            _ = [
                event async for event in _stream(provider, endpoint, _request(protocol))
            ]
        assert failure.value.status_code == 401
        assert len(bodies) == 3 and endpoint.calls == [False, True, False]
        assert all(wire.close_calls == 1 for wire in wires)


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses", "messages"])
@pytest.mark.parametrize("refresh", [False, True])
async def test_credential_resolution_preserves_admission_order(
    protocol: str, refresh: bool
) -> None:
    class FailingEndpoint(Endpoint):
        failed = False

        @override
        async def endpoint(self, *, force_refresh: bool = False) -> HttpEndpoint:
            if force_refresh == refresh and not self.failed:
                self.failed = True
                self.calls.append(force_refresh)
                raise httpx.ReadError("credential service unavailable")
            return await super().endpoint(force_refresh=force_refresh)

    def respond(ordinal: int) -> tuple[int, JsonValue]:
        if refresh and ordinal == 1:
            return 401, {"type": "authentication_error", "message": "expired"}
        return 200, events_for(protocol)

    async with _transport(protocol, respond, endpoint=FailingEndpoint()) as (
        provider,
        endpoint,
        bodies,
        wires,
        _,
    ):
        with pytest.raises(ExecutionFailure, match="credential service unavailable"):
            _ = [
                event async for event in _stream(provider, endpoint, _request(protocol))
            ]
        assert endpoint.calls == ([False, True] if refresh else [False])
        assert len(bodies) == int(refresh)
        assert all(wire.close_calls == 1 for wire in wires)


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses", "messages"])
@pytest.mark.parametrize("failure_kind", ["authentication", "reasoning"])
async def test_committed_output_prevents_generation_corrections(
    protocol: str, failure_kind: str
) -> None:
    error = (
        {
            "type": "authentication_error",
            "code": "invalid_api_key",
            "message": "expired",
        }
        if failure_kind == "authentication"
        else _reasoning_error()
    )
    if protocol == "responses" and failure_kind == "reasoning":
        error["code"] = "invalid_request_error"
    events = _partial(protocol, "already visible " * 5000)
    events.append({"type": "error", "error": error})

    def callback(_: object) -> tuple[int, JsonValue]:
        return (200, events)

    async with _transport(protocol, callback) as (
        provider,
        endpoint,
        bodies,
        wires,
        _,
    ):
        output = await delivered(
            _stream(provider, endpoint, _request(protocol)), "messages"
        )
        assert parse_sse_text(output)[-1].event == "error"
        assert "already visible" in output
        assert len(bodies) == 1 and endpoint.calls == [False]
        assert all(wire.close_calls == 1 for wire in wires)


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["chat", "responses", "messages"])
async def test_cancelled_forced_resolution_closes_attempt_and_releases_admission(
    protocol: str,
) -> None:
    entered = asyncio.Event()
    wires: list[Wire] = []

    class BlockingEndpoint(Endpoint):
        @override
        async def endpoint(self, *, force_refresh: bool = False) -> HttpEndpoint:
            if force_refresh:
                self.calls.append(force_refresh)
                assert len(wires) > 0 and all(wire.close_calls == 1 for wire in wires)
                entered.set()
                await asyncio.Event().wait()
            return await super().endpoint(force_refresh=force_refresh)

    async def consume(
        provider: AnthropicMessagesTransport
        | OpenAIChatTransport
        | OpenAIResponsesTransport,
        endpoint: Endpoint,
    ) -> list[StreamOutput]:
        return [
            event async for event in _stream(provider, endpoint, _request(protocol))
        ]

    def callback(_: object) -> tuple[int, JsonValue]:
        return (401, {"type": "authentication_error", "message": "expired"})

    async with _transport(
        protocol,
        callback,
        endpoint=BlockingEndpoint(),
    ) as (provider, endpoint, bodies, owned_wires, admission):
        wires = owned_wires
        task = asyncio.create_task(consume(provider, endpoint))
        try:
            await asyncio.wait_for(entered.wait(), timeout=3)
        finally:
            await cancel_and_assert_cancelled(task)
        assert len(bodies) == 1 and endpoint.calls == [False, True]
        execution = admission.start_execution()
        attempt = await asyncio.wait_for(
            execution.open_attempt(ProviderOperationKind.GENERATION), timeout=3
        )
        await attempt.aclose()
        execution.abandon()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure_kind", ["authentication", "stream_usage"])
async def test_committed_chat_continuation_has_separate_body_correction_scope(
    failure_kind: str,
) -> None:
    def respond(ordinal: int) -> tuple[int, JsonValue]:
        if ordinal == 1:
            return 200, _partial("chat", "already visible " * 5000)
        if ordinal == 2:
            if failure_kind == "authentication":
                return 401, {"type": "authentication_error", "message": "expired"}
            return 400, {
                "type": "invalid_request_error",
                "message": "stream_options is unsupported",
            }
        completed = _partial("chat", "completed")
        object_array(completed[-1]["choices"])[0]["finish_reason"] = "stop"
        return 200, completed

    async with _transport("chat", respond) as (provider, endpoint, bodies, wires, _):
        output = await delivered(
            _stream(provider, endpoint, _request("chat")), "messages"
        )
        parsed = parse_sse_text(output)
        if failure_kind == "authentication":
            assert parsed[-1].event == "error"
            assert len(bodies) == 2
        else:
            assert len(bodies) == 3
            assert object_payload(bodies[1])["stream_options"] == {
                "include_usage": True
            }
            assert "stream_options" not in bodies[2]
            assert sum(event.event == "message_stop" for event in parsed) == 1, parsed[
                -1
            ]
        assert "already visible" in output
        assert endpoint.calls == [False] * len(bodies)
        assert all(wire.close_calls == 1 for wire in wires)
