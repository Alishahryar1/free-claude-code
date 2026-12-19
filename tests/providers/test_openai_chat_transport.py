"""Chat execution borrows HTTP resources and releases shared admission."""

import asyncio
import json
from collections.abc import AsyncIterator, Mapping
from typing import override

import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.anthropic.sse import parse_sse_text
from free_claude_code.core.chat_completions.request import ChatRequest
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.json_types import JsonObject, JsonValue, load_json_value
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.providers.admission import ProviderAdmissionController
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    OpenAIChatBehavior,
    OpenAIChatProfile,
    OpenAIChatRequestPolicy,
    OpenAIChatTransport,
)
from free_claude_code.providers.openai_chat.transport import PreparedBodyValidator
from tests.assertions import cancel_and_assert_cancelled
from tests.provider_calls import provider_call
from tests.providers.request_factory import make_messages_request
from tests.providers.responses_support import responses_client
from tests.providers.support import capture_openai_chat_wire_body
from tests.wire_payload import decode_object, object_payload, string_payload

pytestmark = pytest.mark.asyncio


async def test_capture_rejects_stream_in_prepared_body() -> None:
    with pytest.raises(TypeError, match="stream"):
        await capture_openai_chat_wire_body(
            {
                "model": "model",
                "messages": [{"role": "user", "content": "hello"}],
                "stream": False,
            }
        )


def _transport(
    client: AsyncOpenAI, *, validate: PreparedBodyValidator | None = None
) -> OpenAIChatTransport:
    return OpenAIChatTransport(
        client=client,
        validate_prepared_body=validate,
        admission=ProviderAdmissionController(
            provider_name="TEST",
            rate_limit=100,
            rate_window=1,
            max_concurrency=1,
            max_attempts=1,
        ),
        behavior=OpenAIChatBehavior(
            OpenAIChatProfile(
                OpenAIChatRequestPolicy("TEST", ReasoningReplayMode.REASONING_CONTENT),
                NO_REASONING,
            )
        ),
        read_timeout_s=2,
        log_raw_sse_events=False,
        log_api_error_tracebacks=False,
    )


def _success(
    content: str = "hello", *, usage_trailer: JsonObject | None = None
) -> httpx2.Response:
    envelope: JsonObject = {
        "id": "chat_test",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "model",
    }
    chunks: list[JsonObject] = [
        {
            **envelope,
            "choices": [
                {"index": 0, "delta": {"content": content}, "finish_reason": "stop"}
            ],
        }
    ]
    if usage_trailer is not None:
        chunks.append(envelope | usage_trailer)
    frames = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks)
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=frames + "data: [DONE]\n\n",
    )


async def test_chat_headers_stay_out_of_prepared_json() -> None:
    prepared: list[Mapping[str, JsonValue]] = []

    async def validate(body: Mapping[str, JsonValue]) -> None:
        prepared.append(body)

    def reply(request: httpx2.Request) -> httpx2.Response:
        assert request.headers["x-route"] == "transport"
        assert decode_object(request.content)["extra_headers"] == {"x-route": "literal"}
        return _success()

    async with responses_client(reply) as client:
        transport = _transport(client, validate=validate)
        headers = {"x-route": "transport"}
        stream = transport.stream_chat(
            ChatRequest.model_validate(
                {
                    "model": "model",
                    "messages": [{"role": "user", "content": "hello"}],
                    "extra_headers": {"x-route": "literal"},
                }
            ),
            provider_call("model"),
            extra_headers=headers,
        )
        headers["x-route"] = "next-request"
        frames = [frame async for event in stream for frame in event.frames]
    assert frames[-1] == "data: [DONE]\n\n"
    assert len(prepared) == 1
    assert "extra_headers" not in prepared[0]


async def _consume(transport: OpenAIChatTransport, wire: str) -> str:
    stream = (
        transport.stream_messages(
            make_messages_request("model"), provider_call("model")
        )
        if wire == "messages"
        else transport.stream_responses(
            OpenAIResponsesRequest(model="model", input="hello"), provider_call("model")
        )
    )
    return "".join([frame async for event in stream for frame in event.frames])


@pytest.mark.parametrize("wire", ["messages", "responses"])
@pytest.mark.parametrize(
    "choices",
    [{}, {"choices": None}, {"choices": []}],
    ids=["omitted", "null", "empty"],
)
async def test_usage_trailer_without_choices_completes_translated_stream(
    wire: str, choices: JsonObject
) -> None:
    trailer: JsonObject = {
        **choices,
        "usage": {"prompt_tokens": 22, "completion_tokens": 4, "total_tokens": 26},
    }
    async with AsyncOpenAI(
        api_key="test",
        base_url="https://provider.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(
                lambda request: _success(usage_trailer=trailer)
            )
        ),
    ) as client:
        events = parse_sse_text(await _consume(_transport(client), wire))

    if wire == "messages":
        assert events[-1].event == "message_stop"
        usage = next(
            object_payload(event.data["usage"])
            for event in events
            if event.event == "message_delta"
        )
    else:
        assert events[-1].event == "response.completed"
        usage = object_payload(object_payload(events[-1].data["response"])["usage"])
    assert usage["input_tokens"] == 22
    assert usage["output_tokens"] == 4


async def test_error_shaped_model_text_is_not_a_protocol_error() -> None:
    content = '{"error":{"type":"invalid_request_error","code":400}}'
    async with AsyncOpenAI(
        api_key="test",
        base_url="https://provider.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(
            transport=httpx2.MockTransport(lambda request: _success(content))
        ),
    ) as client:
        result = await _consume(_transport(client), "messages")
    payloads = [
        load_json_value(line[6:])
        for line in result.splitlines()
        if line.startswith("data: ")
    ]
    assert (
        "".join(
            string_payload(
                object_payload(object_payload(p).get("delta", {})).get("text", "")
            )
            for p in payloads
        )
        == content
    )
    assert object_payload(payloads[-1])["type"] == "message_stop"


@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_borrowed_client_remains_usable_after_failed_and_successful_turns(
    wire: str,
) -> None:
    calls = 0

    def reply(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        if request.url.path.endswith("/models"):
            return httpx2.Response(200, json={"data": [{"id": "model"}]})
        calls += 1
        if calls == 1:
            return httpx2.Response(401, json={"error": {"message": "expired"}})
        return _success()

    async with AsyncOpenAI(
        api_key="test",
        base_url="https://provider.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    ) as client:
        transport = _transport(client)
        with pytest.raises(ExecutionFailure):
            await _consume(transport, wire)
        async with asyncio.timeout(2):
            assert "hello" in await _consume(transport, wire)
        assert not client.is_closed()
        assert (await client.models.list()).data[0].id == "model"
        assert calls == 2


@pytest.mark.parametrize("wire", ["messages", "responses"])
async def test_cancelled_turn_closes_its_stream_and_releases_admission(
    wire: str,
) -> None:
    reading = asyncio.Event()
    closed = asyncio.Event()

    class BlockedStream(httpx2.AsyncByteStream):
        @override
        async def __aiter__(self) -> AsyncIterator[bytes]:
            reading.set()
            await asyncio.Event().wait()
            yield b""

        @override
        async def aclose(self) -> None:
            closed.set()

    calls = 0

    def reply(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=BlockedStream(),
            )
        return _success()

    async with AsyncOpenAI(
        api_key="test",
        base_url="https://provider.invalid/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(reply)),
    ) as client:
        transport = _transport(client)
        task = asyncio.create_task(_consume(transport, wire))
        try:
            async with asyncio.timeout(2):
                await reading.wait()
            await cancel_and_assert_cancelled(task)
            assert closed.is_set()
            assert not client.is_closed()
            # One concurrency slot: this hangs if the cancelled attempt retains it.
            async with asyncio.timeout(2):
                assert "hello" in await _consume(transport, wire)
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
