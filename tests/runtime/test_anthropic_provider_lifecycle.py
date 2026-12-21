"""Credential changes create fresh Anthropic state while retained leases drain."""

from typing import override

import httpx
import pytest

from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.config.settings import Settings
from free_claude_code.providers.admission_registry import ProviderAdmissionRegistry
from free_claude_code.providers.anthropic import AnthropicProvider
from free_claude_code.providers.runtime import ProviderRuntime
from free_claude_code.providers.runtime.config import build_provider_config
from free_claude_code.runtime.provider_manager import ProviderRuntimeManager
from tests.providers.support import immediate_admission
from tests.providers.test_anthropic_discovery import metadata


@pytest.mark.asyncio
async def test_workspace_replacement_retires_http_and_capabilities_with_lease() -> None:
    class Transport(httpx.MockTransport):
        closed = False

        @override
        async def aclose(self) -> None:
            await super().aclose()
            self.closed = True

    transports: list[Transport] = []
    requests: list[httpx.Request] = []

    def factory(
        settings: Settings,
        registry: ProviderAdmissionRegistry,
        history_cache: object = None,
    ) -> ProviderRuntime:
        def handle(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if settings.providers["anthropic"].options["workspace_id"] == "new":
                return httpx.Response(403, json={"error": {"type": "permission_error"}})
            if request.url.path == "/v1/models":
                return httpx.Response(
                    200,
                    json={"data": [metadata("same-model", True)], "has_more": False},
                )
            return httpx.Response(200, json=metadata("same-model", True))

        transport = Transport(handle)
        transports.append(transport)
        owner = AnthropicProvider(
            build_provider_config(PROVIDER_CATALOG["anthropic"], settings),
            workspace_id=settings.providers["anthropic"].options["workspace_id"],
            admission=immediate_admission(max_attempts=1),
            transport=transport,
        )
        return ProviderRuntime(settings, registry, None, {("anthropic", 1): owner})

    async def commit() -> None:
        return None

    settings = settings_from_env(
        {
            "MODEL": "anthropic/same-model",
            "NVIDIA_NIM_API_KEY": (),
            "ANTHROPIC_API_KEY": "old-key",
            "ANTHROPIC_WORKSPACE_ID": "old",
        }
    )
    manager = ProviderRuntimeManager(settings, runtime_factory=factory)
    old_lease = await manager.acquire()
    new_lease = None
    try:
        old = await old_lease.resolve_provider("anthropic")
        assert isinstance(old, AnthropicProvider)
        record = await old.model_record("same-model")
        await manager.replace(
            settings_from_env(
                {
                    "MODEL": "anthropic/same-model",
                    "NVIDIA_NIM_API_KEY": (),
                    "ANTHROPIC_API_KEY": "new-key",
                    "ANTHROPIC_WORKSPACE_ID": "new",
                }
            ),
            commit=commit,
        )
        new_lease = await manager.acquire()
        new = await new_lease.resolve_provider("anthropic")
        assert isinstance(new, AnthropicProvider)
        assert new is not old
        # Generic catalog rows may survive failed discovery; native facts do not.
        assert new_lease.model_info("anthropic", "same-model") is not None
        assert (await new.model_record("same-model")).messages.adaptive_thinking is None
        assert await old.model_record("same-model") is record
        previous, current = transports
        assert not previous.closed
        await old_lease.release()
        assert previous.closed
        assert not current.closed
    finally:
        await old_lease.release()
        if new_lease is not None:
            await new_lease.release()
        await manager.close()
    assert all(transport.closed for transport in transports)
    assert {
        (request.headers["anthropic-workspace-id"], request.headers["Authorization"])
        for request in requests
    } == {("old", "Bearer old-key"), ("new", "Bearer new-key")}
