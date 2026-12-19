"""Mistral affinity reaches upstream requests through both public APIs."""

import json
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from typing import override
from unittest.mock import patch

import httpx
import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.config.loader import settings_from_env
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.mistral import MistralProvider
from tests.api.support import create_test_app, provider_manager_for_app
from tests.providers.support import immediate_admission, make_provider_config
from tests.providers.test_opencode import _chat_event_stream
from tests.wire_payload import response_object


@asynccontextmanager
async def mistral_wire(
    handler: Callable[[httpx2.Request, int], Awaitable[httpx2.Response]] | None = None,
) -> AsyncGenerator[tuple[httpx.AsyncClient, list[httpx2.Request]]]:
    requests = []

    async def generation(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if handler is not None:
            return await handler(request, len(requests))
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=_chat_event_stream("hello"),
        )

    def sdk(
        *,
        api_key: str | Callable[[], Awaitable[str]],
        base_url: str,
        max_retries: int,
        default_headers: Mapping[str, str] | None,
        timeout: httpx2.Timeout,
        http_client: httpx2.AsyncClient | None,
    ) -> AsyncOpenAI:
        assert http_client is None
        return AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            max_retries=max_retries,
            default_headers=default_headers,
            timeout=timeout,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(generation)),
        )

    with patch(
        "free_claude_code.providers.openai_chat.client.AsyncOpenAI", side_effect=sdk
    ):
        provider = MistralProvider(
            make_provider_config(
                api_key="test-mistral-key", base_url="https://api.mistral.ai/v1"
            ),
            admission=immediate_admission(provider_name="mistral"),
        )
    app = create_test_app(
        settings_from_env(
            {
                "MODEL": "mistral/mistral-large-latest",
                "MISTRAL_API_KEY": "test-mistral-key",
                "PROXY_AUTH_ENABLED": False,
            }
        ),
        providers={"mistral": provider},
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://fcc.test"
        ) as client:
            yield client, requests
    finally:
        await provider_manager_for_app(app).close()


@pytest.mark.asyncio
@pytest.mark.parametrize("ingress", ["messages", "responses"])
@pytest.mark.parametrize(
    "header",
    [
        "x-opencode-session",
        "x-claude-code-session-id",
        "session-id",
        "session_id",
        "x-grok-session-id",
        "x-meta-ai-gateway-session-id",
        "x-tbh-session-id",
        "x-fcc-launch-id",
    ],
)
async def test_affinity_for_existing_harness_identity(
    ingress: str, header: str
) -> None:
    payload: JsonObject = {"model": "mistral/mistral-large-latest", "stream": True}
    if ingress == "messages":
        payload.update(messages=[{"role": "user", "content": "hello"}], max_tokens=128)
    else:
        payload["input"] = "hello"
    async with mistral_wire() as (client, requests):
        response = await client.post(
            f"/v1/{ingress}", json=payload, headers={header: "conversation-a"}
        )
        assert response.status_code == 200
        assert len(requests) == 1
        assert requests[0].headers.get("x-affinity") == "conversation-a"


class InterruptedStream(httpx2.AsyncByteStream):
    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        event = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "model": "mistral-large-latest",
            "created": 1,
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "prefix " * 10000},
                    "finish_reason": None,
                }
            ],
        }
        yield ("data: " + json.dumps(event) + "\n\n").encode()
        raise httpx2.ReadError("upstream disconnected after partial text")


@pytest.mark.asyncio
@pytest.mark.parametrize("session_id", [None, "conversation-a"])
async def test_nonstream_recovery_keeps_affinity(session_id: str | None) -> None:
    async def handler(request: object, number: int) -> httpx2.Response:
        if number == 1:
            return httpx2.Response(
                200,
                headers={"content-type": "text/event-stream"},
                stream=InterruptedStream(),
            )
        return httpx2.Response(
            200,
            headers={"content-type": "text/event-stream"},
            text=_chat_event_stream("recovered"),
        )

    async with mistral_wire(handler) as (client, requests):
        response = await client.post(
            "/v1/messages",
            json={
                "model": "mistral/mistral-large-latest",
                "stream": False,
                "max_tokens": 32768,
                "messages": [{"role": "user", "content": "long answer"}],
            },
            headers={"x-opencode-session": session_id}
            if session_id not in (None, "")
            else {},
        )
        assert response.status_code == 200
        assert len(requests) == 2
        assert "recovered" in str(response_object(response)["content"])
        assert [request.headers.get("x-affinity") for request in requests] == [
            session_id,
            session_id,
        ]
