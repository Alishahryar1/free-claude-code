"""Session identity across real ingress, routing, provider, and SDK boundaries."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from unittest.mock import patch

import httpx
import httpx2
import pytest
from openai import AsyncOpenAI

from free_claude_code.config.loader import settings_from_env
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.opencode import create_opencode_provider
from free_claude_code.providers.opencode.provider import OpenCodeProvider
from tests.api.support import create_test_app, provider_manager_for_app
from tests.providers.opencode_support import (
    catalog_payload,
    chat_event_stream,
    responses_event_stream,
)
from tests.providers.support import immediate_admission, make_provider_config

pytestmark = pytest.mark.asyncio

OPENCODE_USER_AGENT = "opencode/latest/2.0.10/cli"


def successful_response(request: httpx2.Request) -> httpx2.Response:
    body = (
        responses_event_stream("hello")
        if request.url.path.endswith("/responses")
        else chat_event_stream("hello")
    )
    return httpx2.Response(
        200, headers={"content-type": "text/event-stream"}, text=body
    )


@asynccontextmanager
async def wire_client(
    provider_id: str = "opencode_zen",
    handler: Callable[[httpx2.Request], Awaitable[httpx2.Response]] | None = None,
) -> AsyncGenerator[
    tuple[
        httpx.AsyncClient, OpenCodeProvider, list[httpx2.Request], list[httpx.Request]
    ]
]:
    requests = []
    catalog_requests = []

    async def generation(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        if handler is not None:
            return await handler(request)
        if request.headers.get("x-opencode-session") in (None, ""):
            return httpx2.Response(
                400,
                json={
                    "type": "MissingSessionID",
                    "message": "Missing x-opencode-session",
                },
            )
        return successful_response(request)

    def catalog(request: httpx.Request) -> httpx.Response:
        catalog_requests.append(request)
        return httpx.Response(
            200,
            json=catalog_payload(
                provider_key="opencode-go"
                if provider_id == "opencode_go"
                else "opencode"
            ),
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
        provider = create_opencode_provider(
            make_provider_config(
                api_key="test_opencode_key",
                base_url="https://opencode.ai/zen/v1",
            ),
            provider_id=provider_id,
            admission=immediate_admission(provider_name=provider_id),
            catalog_client=httpx.AsyncClient(transport=httpx.MockTransport(catalog)),
        )
    app = create_test_app(
        settings_from_env(
            {
                "MODEL": f"{provider_id}/responses-selector",
                "OPENCODE_API_KEY": "test_opencode_key",
                "PROXY_AUTH_ENABLED": True,
                "ANTHROPIC_AUTH_TOKEN": "fcc-private-token",
            }
        ),
        providers={provider_id: provider},
    )
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://fcc.test",
            headers={"Authorization": "Bearer fcc-private-token"},
        ) as client:
            yield client, provider, requests, catalog_requests
    finally:
        await provider_manager_for_app(app).close()


def payload(ingress: str, provider_id: str, selector: str) -> JsonObject:
    request: JsonObject = {"model": f"{provider_id}/{selector}", "stream": True}
    if ingress == "responses":
        request["input"] = "hello"
    else:
        request.update(messages=[{"role": "user", "content": "hello"}], max_tokens=128)
    return request


@pytest.mark.parametrize("provider_id", ["opencode_zen", "opencode_go"])
@pytest.mark.parametrize("selector", ["responses-selector", "chat-selector"])
@pytest.mark.parametrize("ingress", ["responses", "messages"])
@pytest.mark.parametrize(
    "header_name,user_agent",
    [("User-Agent", OPENCODE_USER_AGENT), ("uSeR-aGeNt", "claude-cli/2.1.0")],
)
async def test_upstream_receives_one_original_client_user_agent(
    provider_id: str, selector: str, ingress: str, header_name: str, user_agent: str
) -> None:
    async def upstream(request: httpx2.Request) -> httpx2.Response:
        if request.headers.get_list("user-agent") != [user_agent]:
            return httpx2.Response(
                403,
                json={
                    "type": "FreeTierError",
                    "message": "OpenCode's free tier can only be used from within OpenCode",
                },
            )
        return successful_response(request)

    async with wire_client(provider_id, upstream) as (
        client,
        provider,
        requests,
        catalogs,
    ):
        response = await client.post(
            f"/v1/{ingress}",
            json=payload(ingress, provider_id, selector),
            headers={header_name: user_agent, "X-Session-Id": "native-session"},
        )
        assert response.status_code == 200, response.text
        assert requests[-1].headers.get_list("user-agent") == [user_agent]
        assert requests[-1].headers["x-opencode-session"] == "native-session"
        assert requests[-1].headers["authorization"] == "Bearer test_opencode_key"
        assert provider._client.default_headers["User-Agent"] == "opencode"
        assert all(
            request.headers.get_list("user-agent") == ["opencode"]
            for request in catalogs
        )


@pytest.mark.parametrize("provider_id", ["opencode_zen", "opencode_go"])
@pytest.mark.parametrize("selector", ["responses-selector", "chat-selector"])
@pytest.mark.parametrize("user_agent", [None, b"", b" \t ", b"client/caf\xe9"])
async def test_unusable_user_agent_keeps_fallback_after_another_client_request(
    provider_id: str, selector: str, user_agent: bytes | None
) -> None:
    async with wire_client(provider_id) as (client, provider, requests, _catalogs):
        request = payload("responses", provider_id, selector)
        previous = await client.post(
            "/v1/responses",
            json=request,
            headers={"User-Agent": OPENCODE_USER_AGENT, "session-id": "previous"},
        )
        assert previous.status_code == 200, previous.text
        headers = [
            (b"Authorization", b"Bearer fcc-private-token"),
            (b"Session-Id", b"current"),
        ]
        if user_agent is not None:
            headers.append((b"User-Agent", user_agent))
        # A raw Request avoids the API client's automatic HTTPX User-Agent.
        response = await client.send(
            httpx.Request(
                "POST", "http://fcc.test/v1/responses", headers=headers, json=request
            )
        )
        assert response.status_code == 200, response.text
        assert requests[-1].headers.get_list("user-agent") == ["opencode"]
        assert requests[-1].headers["x-opencode-session"] == "current"
        assert provider._client.default_headers["User-Agent"] == "opencode"


@pytest.mark.parametrize("provider_id", ["opencode_zen", "opencode_go"])
@pytest.mark.parametrize("selector", ["responses-selector", "chat-selector"])
@pytest.mark.parametrize("ingress", ["responses", "messages"])
async def test_existing_session_id_reaches_opencode_without_forwarding_other_headers(
    provider_id: str, selector: str, ingress: str
) -> None:
    async with wire_client(provider_id) as (client, provider, requests, catalogs):
        defaults = {
            name: value
            for name, value in provider._client.default_headers.items()
            if isinstance(value, str)
        }
        for name in (
            "Session-Id",
            "X-OpenCode-Session",
            "X-Session-Id",
            "X-Claude-Code-Session-Id",
            "session_id",
            "X-Grok-Session-Id",
            "X-Meta-Ai-Gateway-Session-Id",
            "X-Tbh-Session-Id",
        ):
            for conversation in ("conversation-a", "conversation-a", "conversation-b"):
                response = await client.post(
                    f"/v1/{ingress}",
                    json=payload(ingress, provider_id, selector),
                    headers=[
                        (name.encode(), conversation.encode()),
                        (b"X-Fcc-Launch-Id", b"launcher-fallback"),
                        (b"Cookie", b"private=cookie"),
                        (b"X-Private", b"caf\xe9"),
                    ],
                )
                assert response.status_code == 200, response.text
                upstream = requests[-1]
                assert upstream.headers["x-opencode-session"] == conversation
                assert upstream.headers["authorization"] == "Bearer test_opencode_key"
                assert "cookie" not in upstream.headers
                assert "x-private" not in upstream.headers
                assert "x-fcc-launch-id" not in upstream.headers
        assert {
            name: value
            for name, value in provider._client.default_headers.items()
            if isinstance(value, str)
        } == defaults
        assert all("x-opencode-session" not in request.headers for request in catalogs)


@pytest.mark.parametrize("selector", ["responses-selector", "chat-selector"])
async def test_session_header_precedence_and_absence_do_not_invent_or_reuse_identity(
    selector: str,
) -> None:
    async with wire_client() as (client, _provider, requests, _catalogs):
        request = payload("responses", "opencode_zen", selector)
        response = await client.post(
            "/v1/responses",
            json=request,
            headers={
                "x-opencode-session": "explicit-session",
                "session-id": "native-session",
                "X-Claude-Code-Session-Id": "claude-session",
                "session_id": "dsh-session",
                "x-grok-session-id": "grok-session",
                "x-meta-ai-gateway-session-id": "muse-session",
                "x-fcc-launch-id": "launcher-fallback",
                "User-Agent": OPENCODE_USER_AGENT,
            },
        )
        assert response.status_code == 200, response.text
        assert requests[-1].headers["x-opencode-session"] == "explicit-session"
        response = await client.post(
            "/v1/responses",
            json={**request, "prompt_cache_key": "not-a-conversation"},
            headers={"User-Agent": OPENCODE_USER_AGENT},
        )
        assert response.status_code == 400
        assert "MissingSessionID" in response.text
        assert "x-opencode-session" not in requests[-1].headers
        assert requests[-1].headers.get_list("user-agent") == [OPENCODE_USER_AGENT]


@pytest.mark.parametrize("selector", ["responses-selector", "chat-selector"])
@pytest.mark.parametrize("ingress", ["responses", "messages"])
async def test_launch_fallback_is_stable_until_a_native_conversation_id_is_available(
    selector: str, ingress: str
) -> None:
    async with wire_client() as (client, _provider, requests, _catalogs):
        for launch_id, native_id in (
            ("launch-a", ""),
            ("launch-a", ""),
            ("launch-a", "native-conversation"),
            ("launch-b", ""),
        ):
            response = await client.post(
                f"/v1/{ingress}",
                json=payload(ingress, "opencode_zen", selector),
                headers={"x-fcc-launch-id": launch_id, "session-id": native_id},
            )
            assert response.status_code == 200, response.text
            assert requests[-1].headers["x-opencode-session"] == (
                native_id if native_id != "" else launch_id
            )
            assert "x-fcc-launch-id" not in requests[-1].headers


@pytest.mark.parametrize("selector", ["responses-selector", "chat-selector"])
@pytest.mark.parametrize(
    "session_header",
    [
        "session-id",
        "X-Claude-Code-Session-Id",
        "session_id",
        "X-Grok-Session-Id",
        "X-Meta-Ai-Gateway-Session-Id",
        "X-Tbh-Session-Id",
        "x-fcc-launch-id",
    ],
)
async def test_concurrent_conversations_keep_their_session_ids_during_retry(
    selector: str, session_header: str
) -> None:
    first_arrived = asyncio.Event()
    second_arrived = asyncio.Event()
    attempts = []
    user_agents = []

    async def upstream(request: httpx2.Request) -> httpx2.Response:
        session = request.headers.get("x-opencode-session")
        attempts.append(session)
        user_agents.append(request.headers.get_list("user-agent"))
        if session == "conversation-a" and attempts.count(session) == 1:
            first_arrived.set()
            await second_arrived.wait()
            return httpx2.Response(503, json={"error": {"message": "Try again"}})
        if session == "conversation-b":
            second_arrived.set()
        return successful_response(request)

    async with wire_client(handler=upstream) as (
        client,
        provider,
        requests,
        _catalogs,
    ):
        request = payload("responses", "opencode_zen", selector)
        async with asyncio.timeout(5):
            first = asyncio.create_task(
                client.post(
                    "/v1/responses",
                    json=request,
                    headers={
                        session_header: "conversation-a",
                        "User-Agent": OPENCODE_USER_AGENT,
                    },
                )
            )
            try:
                await first_arrived.wait()
                second = await client.post(
                    "/v1/responses",
                    json=request,
                    headers={
                        session_header: "conversation-b",
                        "User-Agent": "codex-cli/1.0",
                    },
                )
                assert second.status_code == 200, second.text
                result = await first
                assert result.status_code == 200, result.text
            finally:
                _ = first.cancel()
                await asyncio.gather(first, return_exceptions=True)
        assert attempts == ["conversation-a", "conversation-b", "conversation-a"]
        assert len(requests) == 3
        assert user_agents == [
            [OPENCODE_USER_AGENT],
            ["codex-cli/1.0"],
            [OPENCODE_USER_AGENT],
        ]
        response = await client.post(
            "/v1/responses",
            json=request,
            headers={session_header: "conversation-c", "User-Agent": ""},
        )
        assert response.status_code == 200, response.text
        assert requests[-1].headers.get_list("user-agent") == ["opencode"]
        assert provider._client.default_headers["User-Agent"] == "opencode"
