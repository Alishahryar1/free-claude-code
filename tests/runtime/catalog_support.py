"""Wait for owned work in tests without imposing it on catalog consumers."""

import asyncio
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Never, override

import pytest

from free_claude_code.application.model_metadata import (
    ProviderModelInfo,
    ProviderModelRefreshResult,
)
from free_claude_code.application.ports import ProviderCall
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.async_rwlock import AsyncReadWriteLock
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_responses import OpenAIResponsesRequest
from free_claude_code.providers.base import BaseProvider
from free_claude_code.runtime.provider_manager import ProviderRuntimeManager
from tests.providers.support import make_provider_config


class CatalogProvider(BaseProvider):
    """A provider with controllable model discovery and no inference support."""

    def __init__(
        self,
        listing: frozenset[ProviderModelInfo]
        | Exception
        | Callable[[], Awaitable[frozenset[ProviderModelInfo]]] = frozenset(),
    ) -> None:
        super().__init__(
            make_provider_config(api_key="test", base_url="https://provider.invalid/v1")
        )
        self.listing = listing
        self.list_calls = 0
        self.cleanup_calls = 0

    async def cleanup(self) -> None:
        self.cleanup_calls += 1

    async def list_model_infos(self) -> frozenset[ProviderModelInfo]:
        self.list_calls += 1
        if isinstance(self.listing, Exception):
            raise self.listing
        if callable(self.listing):
            return await self.listing()
        return self.listing

    def stream_messages(self, request: MessagesRequest, call: ProviderCall) -> Never:
        pytest.fail("Catalog discovery must not issue a Messages request")

    def stream_responses(
        self, request: OpenAIResponsesRequest, call: ProviderCall
    ) -> Never:
        pytest.fail("Catalog discovery must not issue a Responses request")


class DiscoveryTestRuntime(ProviderRuntimeManager):
    """Observe the actual pass even when the initial catalog is already ready."""

    _pass_task: asyncio.Task[tuple[ProviderModelRefreshResult, ...]] | None = None

    @override
    def _start_pass(
        self, *, refresh: bool = False
    ) -> asyncio.Task[tuple[ProviderModelRefreshResult, ...]]:
        self._pass_task = super()._start_pass(refresh=refresh)
        return self._pass_task

    async def run_startup_discovery(self) -> None:
        self.start_model_list_refresh()
        assert self._pass_task is not None
        await self._pass_task


async def finish_discovery(manager: ProviderRuntimeManager) -> None:
    """Wait for initial readiness, which stays true during later refreshes."""
    async with asyncio.timeout(5):
        while manager.catalog_status()["catalog"] != "ready":
            await asyncio.sleep(0)


async def finish_publication(manager: ProviderRuntimeManager) -> None:
    async with asyncio.timeout(5):
        while manager.catalog_status()["catalog_file"] == "starting":
            await asyncio.sleep(0)


def pause_next_write(
    monkeypatch: pytest.MonkeyPatch, lock: AsyncReadWriteLock
) -> tuple[asyncio.Event, asyncio.Event]:
    """Pause one operation before ownership, allowing a later action to overtake it."""
    entered, release = asyncio.Event(), asyncio.Event()
    original = lock.write
    first = True

    @asynccontextmanager
    async def held() -> AsyncGenerator[None]:
        nonlocal first
        if first:
            first = False
            entered.set()
            await release.wait()
        async with original():
            yield

    monkeypatch.setattr(lock, "write", held)
    return entered, release


def models_payload(*model_ids: str) -> JsonObject:
    return {
        "data": [
            {
                "id": model_id,
                "provider_model_ref": (
                    model_id.removeprefix("claude-3-freecc-no-thinking/")
                ),
                "display_name": model_id,
            }
            for model_id in model_ids
        ]
    }
