"""Both OpenAI egresses borrow isolated request credentials and one retry budget."""

import asyncio
import json
from collections.abc import AsyncIterator
from copy import deepcopy
from typing import override

import httpx
import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.core.anthropic import ReasoningReplayMode
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.failures import ExecutionFailure
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.core.reasoning import DEFAULT_REASONING_POLICY, ReasoningPolicy
from free_claude_code.core.stream_output import StreamOutput
from free_claude_code.providers.endpoint_types import HttpEndpoint
from free_claude_code.providers.openai_chat import (
    NO_REASONING,
    NamedEffortReasoning,
    OpenAIChatProfile,
    OpenAIChatProvider,
    OpenAIChatRequestPolicy,
    OpenAIChatTransport,
)
from free_claude_code.providers.openai_responses import OpenAIResponsesTransport
from tests.provider_calls import provider_call
from tests.providers.chat_support import make_chat_transport
from tests.providers.support import immediate_admission, make_provider_config
from tests.wire_payload import decode_object


class Context:
    def __init__(
        self, name: str, *, token: str | None = "key", authorization: str | None = None
    ) -> None:
        self.name = name
        self.token = token
        self.authorization = authorization
        self.calls: list[bool] = []

    async def endpoint(self, *, force_refresh: bool = False) -> HttpEndpoint:
        self.calls.append(force_refresh)
        headers = {
            "X-Session": self.name,
            "uSeR-AgEnT": f"context-{self.name}",
            "accept": "text/event-stream",
        }
        if self.authorization not in (None, ""):
            headers["authorization"] = self.authorization
        return HttpEndpoint(
            f"https://{self.name}.invalid/",
            headers,
            f"{self.token}-fresh"
            if force_refresh and self.token not in (None, "")
            else self.token,
        )


def _response(request: httpx2.Request) -> httpx2.Response:
    if request.url.path.endswith("/responses"):
        payload: JsonObject = {
            "type": "response.completed",
            "response": {
                "id": "resp",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": "upstream",
                "output": [],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        }
    else:
        payload = {
            "id": "chat",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "upstream",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        }
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        text=f"data: {json.dumps(payload)}\n\ndata: [DONE]\n\n",
    )


def _transport(
    client: AsyncOpenAI, *, responses: bool, pool: httpx2.AsyncBaseTransport
) -> OpenAIChatTransport | OpenAIResponsesTransport:
    admission = immediate_admission(max_attempts=3)
    if responses:
        return OpenAIResponsesTransport(
            client=client,
            admission=admission,
            provider_name="TEST",
            read_timeout_s=3,
            log_raw_sse_events=False,
            endpoint_transport=pool,
        )
    return make_chat_transport(client, admission=admission, endpoint_transport=pool)


def _stream(
    transport: OpenAIChatTransport | OpenAIResponsesTransport,
    context: Context,
    *,
    responses_ingress: bool,
) -> AsyncIterator[StreamOutput]:
    if responses_ingress:
        return transport.stream_responses(
            OpenAIResponsesRequest(model="upstream", input="hi"),
            provider_call(
                "public",
                reasoning=DEFAULT_REASONING_POLICY,
                input_tokens=1,
            ),
            endpoint_context=context,
        )
    return transport.stream_messages(
        MessagesRequest(model="upstream", messages=[{"role": "user", "content": "hi"}]),
        provider_call(
            "public",
            reasoning=DEFAULT_REASONING_POLICY,
            input_tokens=1,
        ),
        endpoint_context=context,
    )


async def _consume(stream: AsyncIterator[StreamOutput]) -> None:
    assert len([frame async for event in stream for frame in event.frames]) > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("refresh", [False, True])
@pytest.mark.parametrize("responses_ingress", [False, True])
async def test_responses_credential_failure_does_not_retry_generation(
    refresh: bool,
    responses_ingress: bool,
) -> None:
    class FailingContext(Context):
        @override
        async def endpoint(self, *, force_refresh: bool = False) -> HttpEndpoint:
            if not refresh or force_refresh:
                self.calls.append(force_refresh)
                raise httpx.ReadError("credential service unavailable")
            return await super().endpoint(force_refresh=force_refresh)

    requests: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        return httpx2.Response(401, json={"error": {"message": "expired"}})

    pool = httpx2.MockTransport(handler)
    async with AsyncOpenAI(
        api_key="base",
        http_client=httpx2.AsyncClient(transport=pool),
        max_retries=0,
    ) as client:
        context = FailingContext("a")
        with pytest.raises(ExecutionFailure, match="credential service unavailable"):
            await _consume(
                _stream(
                    _transport(client, responses=True, pool=pool),
                    context,
                    responses_ingress=responses_ingress,
                )
            )
    assert len(requests) == int(refresh)
    assert context.calls == ([False, True] if refresh else [False])


@pytest.mark.asyncio
@pytest.mark.parametrize("responses", [False, True])
@pytest.mark.parametrize("responses_ingress", [False, True])
async def test_concurrent_endpoint_views_do_not_share_headers_or_close_base(
    responses: bool, responses_ingress: bool
) -> None:
    seen: list[httpx2.Request] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return _response(request)

    pool = httpx2.MockTransport(handler)
    async with AsyncOpenAI(
        api_key="base-secret",
        organization="old-org",
        project="old-project",
        base_url="https://original.invalid",
        default_headers={
            "X-Old": "base",
            "accept": "application/json",
            "user-agent": "base-client",
        },
        default_query={"old": "secret"},
        http_client=httpx2.AsyncClient(
            transport=pool,
            auth=("old-user", "old-password"),
            headers={"X-Secret": "old"},
            params={"old-http": "secret"},
            cookies={"old-cookie": "secret"},
        ),
    ) as client:
        transport = _transport(client, responses=responses, pool=pool)
        a = Context("a", authorization="Bearer session-a")
        b = Context("b", token=None)
        await asyncio.gather(
            _consume(_stream(transport, a, responses_ingress=responses_ingress)),
            _consume(_stream(transport, b, responses_ingress=responses_ingress)),
        )
        for request in seen:
            assert request.headers.get_list("accept") == ["text/event-stream"]
            assert request.headers.get_list("user-agent") == [
                f"context-{request.headers['X-Session']}"
            ]
            assert "X-Old" not in request.headers and request.url.query == b""
            assert "X-Secret" not in request.headers and "Cookie" not in request.headers
            assert (
                "OpenAI-Organization" not in request.headers
                and "OpenAI-Project" not in request.headers
            )
            if request.url.host == "a.invalid":
                assert request.headers.get_list("authorization") == ["Bearer session-a"]
                assert request.headers["X-Session"] == "a"
            else:
                assert "authorization" not in request.headers
                assert request.headers["X-Session"] == "b"
        assert len(seen) == 2
        assert client.api_key == "base-secret" and client.organization == "old-org"
        assert not client.is_closed()


@pytest.mark.asyncio
async def test_chat_provider_cleanup_leaves_injected_client_open() -> None:
    async with AsyncOpenAI(
        api_key="base",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_response)),
    ) as client:
        provider = OpenAIChatProvider(
            make_provider_config(None, "https://original.invalid"),
            profile=OpenAIChatProfile(
                OpenAIChatRequestPolicy("TEST", ReasoningReplayMode.REASONING_CONTENT),
                NO_REASONING,
            ),
            admission=immediate_admission(),
            client=client,
        )
        await provider.cleanup()
        assert not client.is_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize("responses", [False, True])
@pytest.mark.parametrize("responses_ingress", [False, True])
@pytest.mark.parametrize("status", [401, 403])
async def test_http_auth_refresh_is_request_scoped_and_bounded(
    responses: bool, responses_ingress: bool, status: int
) -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            assert request.headers["Authorization"] == "Bearer key"
            return httpx2.Response(status, json={"error": {"message": "expired"}})
        assert request.headers["Authorization"] == "Bearer key-fresh"
        return _response(request)

    pool = httpx2.MockTransport(handler)
    async with AsyncOpenAI(
        api_key="base",
        base_url="https://unused.invalid",
        http_client=httpx2.AsyncClient(transport=pool),
    ) as client:
        context = Context("a")
        await _consume(
            _stream(
                _transport(client, responses=responses, pool=pool),
                context,
                responses_ingress=responses_ingress,
            )
        )
    assert calls == 2 and context.calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("responses", [False, True])
async def test_repeated_rejection_cannot_refresh_again_with_budget_remaining(
    responses: bool,
) -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return httpx2.Response(
            401,
            headers={"x-should-retry": "true"},
            json={"error": {"message": "expired"}},
        )

    pool = httpx2.MockTransport(handler)
    async with AsyncOpenAI(
        api_key="base",
        base_url="https://unused.invalid",
        http_client=httpx2.AsyncClient(transport=pool),
    ) as client:
        context = Context("a")
        with pytest.raises(ExecutionFailure):
            await _consume(
                _stream(
                    _transport(client, responses=responses, pool=pool),
                    context,
                    responses_ingress=True,
                )
            )
    assert calls == 2 and context.calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("responses_ingress", [False, True])
@pytest.mark.parametrize(
    "responses,wrapped", [(False, True), (True, True), (True, False)]
)
async def test_stream_authentication_refreshes_before_commit(
    responses: bool, responses_ingress: bool, wrapped: bool
) -> None:
    calls = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls > 1:
            return _response(request)
        failure = {
            "code": "invalid_api_key",
            "type": "authentication_error",
            "message": "expired",
        }
        payload = {"error": failure} if wrapped else {**failure, "type": "error"}
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {json.dumps(payload)}\n\n",
        )

    pool = httpx2.MockTransport(handler)
    async with AsyncOpenAI(
        api_key="base", http_client=httpx2.AsyncClient(transport=pool)
    ) as client:
        context = Context("a")
        await _consume(
            _stream(
                _transport(client, responses=responses, pool=pool),
                context,
                responses_ingress=responses_ingress,
            )
        )
    assert calls == 2 and context.calls == [False, True]


@pytest.mark.asyncio
@pytest.mark.parametrize("correction", ["history", "reasoning"])
async def test_stream_authentication_precedes_overlapping_request_correction(
    correction: str,
) -> None:
    bodies = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(decode_object(request.content))
        if len(bodies) > 1:
            return _response(request)
        failure = {
            "type": "authentication_error"
            if correction == "history"
            else "invalid_request_error",
            "code": "invalid_api_key",
            "message": "invalid signature in thinking block"
            if correction == "history"
            else "reasoning_effort is unsupported",
        }
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=f"data: {json.dumps({'error': failure})}\n\n",
        )

    request = MessagesRequest.model_validate(
        {
            "model": "upstream",
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {"type": "redacted_thinking", "data": "opaque-original"},
                        {"type": "text", "text": "17"},
                    ],
                },
                {"role": "user", "content": "continue"},
            ],
        }
    )
    original = deepcopy(request.model_dump())
    pool = httpx2.MockTransport(handler)
    async with AsyncOpenAI(
        api_key="base", http_client=httpx2.AsyncClient(transport=pool), max_retries=0
    ) as client:
        transport = make_chat_transport(
            profile=OpenAIChatProfile(
                OpenAIChatRequestPolicy("TEST", ReasoningReplayMode.REASONING_CONTENT),
                NamedEffortReasoning((), disabled_value="none"),
                structured_reasoning_details=True,
            ),
            admission=immediate_admission(max_attempts=3),
            client=client,
            endpoint_transport=pool,
        )
        context = Context("a")
        await _consume(
            transport.stream_messages(
                request,
                provider_call(request.model, reasoning=ReasoningPolicy.prefer_off()),
                endpoint_context=context,
            )
        )
    assert context.calls == [False, True]
    assert len(bodies) == 2 and bodies[1] == bodies[0]
    assert "opaque-original" in json.dumps(bodies[0])
    assert bodies[0]["reasoning_effort"] == "none"
    assert request.model_dump() == original
