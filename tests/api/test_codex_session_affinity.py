"""Codex session affinity reads client headers as they arrive over HTTP."""

import httpx
import httpx2
import pytest

from free_claude_code.config.loader import settings_from_env
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.openai_codex.provider import OpenAICodexProvider
from tests.api.support import create_test_app, provider_manager_for_app
from tests.providers.responses_support import (
    FakeCodexAuth,
    codex_config,
    complete_stream,
)
from tests.providers.support import immediate_admission


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ingress", "header"),
    [("messages", "x-claude-code-session-id"), ("responses", "session-id")],
)
async def test_conflicting_session_headers_do_not_select_a_session(
    ingress: str, header: str
) -> None:
    sessions: list[str] = []

    async def generation(request: httpx2.Request) -> httpx2.Response:
        sessions.append(request.headers["session_id"])
        return httpx2.Response(200, content=complete_stream("hello").encode())

    provider = OpenAICodexProvider(
        codex_config(),
        auth=FakeCodexAuth(),
        admission=immediate_admission(provider_name="openai"),
        transport=httpx2.MockTransport(generation),
    )
    app = create_test_app(
        settings_from_env({"MODEL": "openai/gpt-test", "PROXY_AUTH_ENABLED": False}),
        providers={"openai": provider},
    )
    payload: JsonObject = {"model": "openai/gpt-test", "stream": True}
    if ingress == "messages":
        payload.update(messages=[{"role": "user", "content": "hello"}], max_tokens=128)
    else:
        payload["input"] = "hello"
    first = "f19abefa-dc13-432e-9217-7af3aa386525"
    second = "b62620a5-75a1-4ae1-9963-96d3f3334350"
    conflicting = [(header, first), (header, second)]
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://fcc.test"
        ) as client:
            for headers in (
                [(header, first)],
                [(header, first), (header, first)],
                [(header, first), (header, first.upper())],
                conflicting,
                conflicting,
            ):
                response = await client.post(
                    f"/v1/{ingress}", json=payload, headers=headers
                )
                assert response.status_code == 200
    finally:
        await provider_manager_for_app(app).close()

    assert len(sessions) == 5
    # Repeating one UUID, in any case, still names the same conversation.
    assert sessions[0] == sessions[1] == sessions[2]
    # A conflict falls back to a fresh session for every request.
    assert len(set(sessions[2:])) == 3
