"""Request failures stay fixed while shared recovery continues."""

import asyncio
from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import override

import httpx
import httpx2
import pytest

from free_claude_code.config.settings import Settings
from free_claude_code.core.diagnostics import ERROR_DETAIL_DISPLAY_CAP_BYTES
from free_claude_code.providers.admission import ProviderAdmissionController
from free_claude_code.providers.custom import CustomProvider
from free_claude_code.providers.openai_client import OpenAIRequestClient
from free_claude_code.providers.runtime.config import build_custom_provider_config
from tests.api.support import create_test_app
from tests.api.test_four_protocol_matrix import ingress_request
from tests.api.test_retry_after_cooldown import cooldown_clock as cooldown_clock
from tests.providers.support import immediate_admission
from tests.providers.test_anthropic_provider import native_body
from tests.providers.test_anthropic_provider import provider as anthropic_provider
from tests.providers.test_custom_provider import definition
from tests.providers.test_custom_provider import provider as custom_provider
from tests.wire_payload import object_payload, response_object, string_payload


class DelayedResponseClose(httpx.AsyncByteStream):
    def __init__(self, closing: asyncio.Event, release: asyncio.Event) -> None:
        self.closing = closing
        self.release = release

    @override
    async def __aiter__(self) -> AsyncIterator[bytes]:
        # The bounded error reader leaves the response open for the attempt scope.
        yield b"x" * (ERROR_DETAIL_DISPLAY_CAP_BYTES + 1)

    @override
    async def aclose(self) -> None:
        self.closing.set()
        await self.release.wait()


def assert_cooldown(response: httpx.Response, detail: str, seconds: int = 3600) -> None:
    assert response.status_code == 429, response.text
    assert response.headers["x-should-retry"] == "false"
    error = response_object(response)["error"]
    assert object_payload(error)["type"] == "rate_limit_error"
    assert f"{seconds} seconds" in string_payload(object_payload(error)["message"]), (
        string_payload(object_payload(error)["message"]).split("Upstream error:")[0]
    )
    assert detail in string_payload(object_payload(error)["message"])


@pytest.mark.asyncio
async def test_active_request_keeps_failure_through_response_close(
    cooldown_clock: SimpleNamespace,
) -> None:
    calls = 0
    first_entered = asyncio.Event()
    both_entered = asyncio.Event()
    first_closing = asyncio.Event()
    release_first = asyncio.Event()
    detail = "longer upstream cooldown"

    async def upstream(request: object) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            first_entered.set()
            await both_entered.wait()
            return httpx.Response(
                429,
                headers={"retry-after": "120"},
                stream=DelayedResponseClose(first_closing, release_first),
            )
        both_entered.set()
        await first_closing.wait()
        return httpx.Response(
            429,
            headers={"retry-after": "3600"},
            json={"error": {"type": "rate_limit_error", "message": detail}},
        )

    app = create_test_app(
        Settings(MODEL="anthropic/primary"),
        providers={
            "anthropic": anthropic_provider(
                upstream, admission=immediate_admission(max_attempts=10)
            )
        },
    )
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client,
        asyncio.timeout(3),
        asyncio.TaskGroup() as tasks,
    ):
        first = tasks.create_task(client.post("/v1/messages", json=native_body(False)))
        await first_entered.wait()
        try:
            second = await client.post("/v1/messages", json=native_body(False))
            fresh = await client.post("/v1/messages", json=native_body(False))
            assert not first.done()
        finally:
            release_first.set()

    assert calls == 2
    for response in (second, fresh):
        assert_cooldown(response, detail)
    assert_cooldown(first.result(), "xxxxxxxx", 120)
    assert detail not in first.result().text


@pytest.mark.parametrize("translated", [False, True])
@pytest.mark.asyncio
async def test_cooldown_during_retry_cleanup_reaches_wire(
    cooldown_clock: SimpleNamespace, translated: bool
) -> None:
    calls = 0
    leader_entered = asyncio.Event()
    follower_entered = asyncio.Event()
    all_entered = asyncio.Event()
    leader_closing = asyncio.Event()
    follower_closing = asyncio.Event()
    release = asyncio.Event()
    detail = "shared upstream cooldown"

    async def upstream(request: object) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            leader_entered.set()
            await all_entered.wait()
            return httpx.Response(
                503,
                headers={"retry-after": "2"},
                stream=DelayedResponseClose(leader_closing, release),
            )
        if calls == 2:
            follower_entered.set()
            await leader_closing.wait()
            return httpx.Response(
                503,
                headers={"retry-after": "2"},
                stream=DelayedResponseClose(follower_closing, release),
            )
        all_entered.set()
        await follower_closing.wait()
        return httpx.Response(
            429,
            headers={"retry-after": "3600"},
            json={"error": {"type": "rate_limit_error", "message": detail}},
        )

    controller = ProviderAdmissionController(provider_name="TEST", jitter=0)
    if translated:
        configured = definition(
            api_format="anthropic_messages", api_keys=["upstream-key"]
        )
        provider_id = configured.provider_id
        settings = Settings(
            MODEL=f"{provider_id}/primary", custom_providers=(configured,)
        )
        instance = CustomProvider(
            build_custom_provider_config(configured, settings),
            definition=configured,
            admission=controller,
            messages_transport=httpx.MockTransport(upstream),
        )
        path, payload = ingress_request("responses", True)
    else:
        provider_id = "anthropic"
        settings = Settings(MODEL="anthropic/primary")
        instance = anthropic_provider(upstream, admission=controller)
        path, payload = "/v1/messages", native_body(False)
    app = create_test_app(settings, providers={provider_id: instance})
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client,
        asyncio.timeout(3),
        asyncio.TaskGroup() as tasks,
    ):
        leader = tasks.create_task(client.post(path, json=payload))
        await leader_entered.wait()
        follower = tasks.create_task(client.post(path, json=payload))
        await follower_entered.wait()
        try:
            cooldown = await client.post(path, json=payload)
            assert not leader.done() and not follower.done()
        finally:
            release.set()

    assert calls == 3
    for response in (cooldown, leader.result(), follower.result()):
        assert_cooldown(response, detail)


@pytest.mark.parametrize("api_format", ["openai_chat", "openai_responses"])
@pytest.mark.asyncio
async def test_owned_client_close_preserves_captured_failure(
    api_format: str, cooldown_clock: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    first_entered = asyncio.Event()
    both_entered = asyncio.Event()
    closing = asyncio.Event()
    release = asyncio.Event()
    original_close = OpenAIRequestClient.aclose
    calls = 0

    async def gated_close(self: OpenAIRequestClient) -> None:
        if not closing.is_set():
            closing.set()
            await release.wait()
        await original_close(self)

    async def upstream(request: object) -> httpx2.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            first_entered.set()
            await both_entered.wait()
            retry_after = "120"
        else:
            both_entered.set()
            await closing.wait()
            retry_after = "3600"
        return httpx2.Response(
            429,
            headers={"retry-after": retry_after},
            json={"error": {"message": f"upstream cooldown {retry_after}"}},
        )

    monkeypatch.setattr(OpenAIRequestClient, "aclose", gated_close)
    configured = definition(api_format=api_format, api_keys=["upstream-key"])
    provider_id = configured.provider_id
    settings = Settings(MODEL=f"{provider_id}/primary", custom_providers=(configured,))
    app = create_test_app(
        settings,
        providers={provider_id: custom_provider(configured, openai_handler=upstream)},
    )
    wire = "messages" if api_format == "openai_chat" else "responses"
    path, payload = ingress_request(wire, wire == "responses")
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client,
        asyncio.timeout(3),
        asyncio.TaskGroup() as tasks,
    ):
        first = tasks.create_task(client.post(path, json=payload))
        await first_entered.wait()
        try:
            second = await client.post(path, json=payload)
            fresh = await client.post(path, json=payload)
            assert not first.done()
        finally:
            release.set()

    assert calls == 2
    for response in (second, fresh):
        assert_cooldown(response, "upstream cooldown 3600")
    assert_cooldown(first.result(), "upstream cooldown 120", 120)


@pytest.mark.asyncio
async def test_ordinary_terminal_failure_survives_cooldown_promotion(
    cooldown_clock: SimpleNamespace,
) -> None:
    leader_entered, late_entered, all_entered = (asyncio.Event() for _ in range(3))
    leader_done, late_closing, release_late = (asyncio.Event() for _ in range(3))
    calls = 0

    async def upstream(request: object) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            leader_entered.set()
            await all_entered.wait()
            return httpx.Response(503, json={"error": {"message": "ordinary backoff"}})
        if calls == 2:
            late_entered.set()
            await leader_done.wait()
            return httpx.Response(
                502, stream=DelayedResponseClose(late_closing, release_late)
            )
        if calls == 3:
            all_entered.set()
            await late_closing.wait()
            return httpx.Response(
                429,
                headers={"retry-after": "3600"},
                json={
                    "error": {
                        "message": "extended shared cooldown",
                        "type": "rate_limit_error",
                    }
                },
            )
        return httpx.Response(
            503,
            headers={"retry-after": "2"},
            json={"error": {"message": "ordinary recovery exhausted"}},
        )

    instance = anthropic_provider(
        upstream,
        admission=ProviderAdmissionController(
            provider_name="TEST", max_attempts=2, base_delay=0, jitter=0
        ),
    )
    app = create_test_app(
        Settings(MODEL="anthropic/primary"), providers={"anthropic": instance}
    )
    async with (
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="http://test"
        ) as client,
        asyncio.timeout(3),
        asyncio.TaskGroup() as tasks,
    ):
        leader = tasks.create_task(client.post("/v1/messages", json=native_body(False)))
        await leader_entered.wait()
        late = tasks.create_task(client.post("/v1/messages", json=native_body(False)))
        await late_entered.wait()
        extending = tasks.create_task(
            client.post("/v1/messages", json=native_body(False))
        )
        try:
            ordinary = await leader
            assert ordinary.status_code == 529, ordinary.text
            leader_done.set()
            latest = await extending
            assert_cooldown(latest, "extended shared cooldown")
            fresh = await client.post("/v1/messages", json=native_body(False))
            assert_cooldown(fresh, "extended shared cooldown")
            assert not late.done()
        finally:
            leader_done.set()
            release_late.set()

    assert calls == 4
    for response in (ordinary, late.result()):
        assert response.status_code == 529, response.text
        assert "ordinary recovery exhausted" in response.json()["error"]["message"]
        assert "Retry this provider route" not in response.text
        assert "extended shared cooldown" not in response.text
