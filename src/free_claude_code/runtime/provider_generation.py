"""Provider discovery and client readiness for one settings snapshot."""

import asyncio
from collections.abc import Callable, Iterable
from typing import Final

from loguru import logger

from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.application.model_metadata import (
    ProviderModelInfo,
    ProviderModelRefreshResult,
)
from free_claude_code.application.ports import ModelCatalogRefresh, ModelCatalogSnapshot
from free_claude_code.application.readiness import InitializationWait
from free_claude_code.config.provider_catalog import PROVIDER_CATALOG
from free_claude_code.core.async_tasks import run_sync_owned
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.token_estimation import initialize_token_estimation
from free_claude_code.providers.base import BaseProvider
from free_claude_code.providers.model_listing import model_infos_from_ids
from free_claude_code.providers.runtime.discovery import (
    is_optional_local_failure,
    is_optional_local_provider,
    model_cache_provider_ids_for_settings,
    model_list_provider_ids_for_settings,
    provider_query_failure_reason,
    referenced_provider_ids,
)
from free_claude_code.providers.runtime.model_cache import ProviderModelCache
from free_claude_code.providers.runtime.runtime import ProviderRuntime

LOCAL_DISCOVERY_TIMEOUT_SECONDS = 5.0
type ConnectedProviderIds = Callable[[], tuple[str, ...]]


class RuntimeReadiness:
    """All generations share a shutdown boundary and one lazy token encoder."""

    def __init__(self) -> None:
        self._closing = False
        self._encoder_task: asyncio.Task[object] | None = None

    @property
    def closing(self) -> bool:
        return self._closing

    def ensure_open(self) -> None:
        if self._closing:
            raise ApplicationUnavailableError("Provider runtime is shutting down.")

    def start_encoder(self) -> asyncio.Task[object]:
        self.ensure_open()
        if self._encoder_task is None:
            self._encoder_task = asyncio.create_task(
                run_sync_owned(initialize_token_estimation)
            )
        return self._encoder_task

    def begin_shutdown(self) -> None:
        self._closing = True

    async def stop_encoder(self) -> None:
        if self._encoder_task is not None:
            _ = self._encoder_task.cancel()
            await asyncio.gather(self._encoder_task, return_exceptions=True)


class ProviderGeneration:
    """Own discovery work and its results for one immutable configuration."""

    def __init__(
        self,
        generation_id: int,
        runtime: ProviderRuntime,
        cache: ProviderModelCache,
        readiness: RuntimeReadiness,
        connected_provider_ids: ConnectedProviderIds,
        inventory_changed: Callable[[], None],
    ) -> None:
        self.generation_id: Final = generation_id
        self.runtime: Final = runtime
        self.settings: Final = runtime.settings
        self.cache: Final = cache
        self._readiness = readiness
        self._connected_provider_ids: ConnectedProviderIds | None = (
            connected_provider_ids
        )
        self._inventory_changed: Callable[[], None] | None = inventory_changed
        self._tasks: dict[str, asyncio.Task[ProviderModelRefreshResult]] = {}
        self._initialized: set[str] = set()
        self._initial_ids: tuple[str, ...] | None = None
        self._initial_complete = False
        self._refresh_task: asyncio.Task[ModelCatalogRefresh] | None = None
        for definition in self.settings.custom_providers:
            if len(definition.model_ids) > 0:
                self.cache.cache_model_infos(
                    definition.provider_id, model_infos_from_ids(definition.model_ids)
                )
                self._initialized.add(definition.provider_id)

    def detach(self) -> None:
        """A retired generation may still finish discovery for existing leases."""
        self._connected_provider_ids = None
        self._inventory_changed = None

    def synchronize_cache_scope(self) -> None:
        if self._connected_provider_ids is not None:
            self.cache.set_available_providers(
                model_cache_provider_ids_for_settings(
                    self.settings, self._connected_provider_ids()
                )
            )

    def snapshot(self) -> ModelCatalogSnapshot:
        return ModelCatalogSnapshot(
            self.settings, self.cache.cached_prefixed_model_infos()
        )

    def is_provider_cached(self, provider_id: str, api_key_number: int) -> bool:
        return self.runtime.is_cached(provider_id, api_key_number)

    async def wait_for_token_estimation(self, wait: InitializationWait) -> None:
        await wait.wait(self._readiness.start_encoder())

    async def resolve_provider(
        self, provider_id: str, api_key_number: int, wait: InitializationWait
    ) -> BaseProvider:
        self._readiness.ensure_open()
        if (task := self.pending_discovery(provider_id)) is not None:
            await wait.wait(task)
        if self.runtime.is_cached(provider_id, api_key_number):
            return await self.runtime.resolve_provider(provider_id, api_key_number)
        waiting = asyncio.create_task(
            self.runtime.resolve_provider(provider_id, api_key_number)
        )
        try:
            return await wait.wait(waiting)
        finally:
            _ = waiting.cancel()
            await asyncio.gather(waiting, return_exceptions=True)

    def provider_infos(self, provider_id: str) -> tuple[ProviderModelInfo, ...]:
        return self.cache.provider_infos(provider_id)

    def cache_model_infos(
        self, provider_id: str, infos: Iterable[ProviderModelInfo]
    ) -> None:
        before = self.cache.provider_infos(provider_id)
        self.cache.cache_model_infos(provider_id, infos)
        if self._inventory_changed is not None and before != self.cache.provider_infos(
            provider_id
        ):
            self._inventory_changed()

    def pending_discovery(
        self, provider_id: str
    ) -> asyncio.Task[ProviderModelRefreshResult] | None:
        if provider_id in self._initialized:
            return None
        return self._provider_task(provider_id)

    async def refresh_provider(self, provider_id: str) -> ProviderModelRefreshResult:
        return await asyncio.shield(self._provider_task(provider_id, refresh=True))

    def _provider_task(
        self, provider_id: str, *, refresh: bool = False
    ) -> asyncio.Task[ProviderModelRefreshResult]:
        task = self._tasks.get(provider_id)
        if task is None or (refresh and task.done()):
            task = asyncio.create_task(self._initialize(provider_id, refresh=refresh))
            self._tasks[provider_id] = task
        return task

    async def _initialize(
        self, provider_id: str, *, refresh: bool
    ) -> ProviderModelRefreshResult:
        failure = await self._discover_provider(provider_id, refresh=refresh)
        self._initialized.add(provider_id)
        if failure is not None:
            return ProviderModelRefreshResult(provider_id, failure_message=failure)
        return ProviderModelRefreshResult(
            provider_id,
            tuple(info.model_id for info in self.cache.provider_infos(provider_id)),
        )

    async def _discover_provider(
        self, provider_id: str, *, refresh: bool
    ) -> str | None:
        definition = self.settings.custom_provider(provider_id)
        if definition is not None and len(definition.model_ids) > 0:
            return None
        try:
            provider = await self.runtime.resolve_provider(provider_id)
            from free_claude_code.providers.admission import (
                quiet_discovery_recovery_logs,
            )

            descriptor = PROVIDER_CATALOG.get(provider_id)
            timeout = (
                LOCAL_DISCOVERY_TIMEOUT_SECONDS
                if descriptor is not None and descriptor.local
                else None
            )
            with quiet_discovery_recovery_logs(
                is_optional_local_provider(self.settings, provider_id)
            ):
                async with asyncio.timeout(timeout):
                    infos = await provider.list_model_infos()
        except Exception as exc:
            message = provider_query_failure_reason(exc)
            log = (
                logger.debug
                if is_optional_local_failure(self.settings, provider_id, message)
                else logger.warning
            )
            log(
                "Provider model discovery skipped: provider={} reason={}",
                provider_id,
                message,
            )
            return message
        self.cache_model_infos(provider_id, infos)
        logger.info(
            "Provider model discovery cached: provider={} models={}",
            provider_id,
            len(infos),
        )
        return None

    def discovery_ids(self, connected: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(
            dict.fromkeys(
                (
                    *referenced_provider_ids(self.settings),
                    *model_list_provider_ids_for_settings(self.settings, connected),
                )
            )
        )

    @property
    def catalog_started(self) -> bool:
        return self._initial_ids is not None

    def begin_catalog(self, connected: tuple[str, ...]) -> None:
        self._initial_ids = self.discovery_ids(connected)

    def start_pass(self, *, refresh: bool = False) -> asyncio.Task[ModelCatalogRefresh]:
        assert self._initial_ids is not None
        if self._refresh_task is not None and not self._refresh_task.done():
            return self._refresh_task
        for provider_id in self._initial_ids:
            _ = self._provider_task(provider_id, refresh=refresh)
        self._refresh_task = asyncio.create_task(self._finish_pass())
        return self._refresh_task

    async def _finish_pass(self) -> ModelCatalogRefresh:
        assert self._initial_ids is not None
        while True:
            tasks = tuple(
                self._provider_task(provider_id) for provider_id in self._initial_ids
            )
            results = await asyncio.gather(*tasks, return_exceptions=True)
            if tasks == tuple(
                self._tasks[provider_id] for provider_id in self._initial_ids
            ):
                break
        for result in results:
            if isinstance(result, asyncio.CancelledError):
                raise result
        outcomes = tuple(
            result
            for result in results
            if isinstance(result, ProviderModelRefreshResult)
            and not is_optional_local_failure(
                self.settings, result.provider_id, result.failure_message
            )
        )
        # Freeze inventory before a later check can change this pass's models.
        self.synchronize_cache_scope()
        refresh = ModelCatalogRefresh(self.snapshot(), outcomes)
        self._initial_complete = True
        self._refresh_task = None
        return refresh

    async def connected_provider_changed(
        self, provider_id: str, *, connected: bool
    ) -> None:
        assert self._initial_ids is not None
        self._initial_ids = tuple(p for p in self._initial_ids if p != provider_id)
        task = self._tasks.pop(provider_id, None)
        if task is not None and not task.done():
            _ = task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._initialized.discard(provider_id)
        self.cache.remove_provider(provider_id)
        if connected:
            self.cache.add_provider(provider_id)
            self._initial_ids += (provider_id,)
            _ = self._provider_task(provider_id)
        self._initial_complete = False
        _ = self.start_pass()

    def discovery_status(self) -> JsonObject:
        providers: JsonObject = {}
        errors: JsonObject = {}
        initial_ids = self._initial_ids if self._initial_ids is not None else ()
        for provider_id in dict.fromkeys((*initial_ids, *self._tasks)):
            task = self._tasks.get(provider_id)
            if task is None or not task.done():
                state = "starting"
            elif task.cancelled() or task.exception() is not None:
                state = "failed"
            else:
                result = task.result()
                message = result.failure_message
                state = "failed" if message is not None else "ready"
                if is_optional_local_failure(self.settings, provider_id, message):
                    state = "unavailable"
                elif message not in (None, ""):
                    errors[provider_id] = message
            providers[provider_id] = state
        return {
            "catalog": "ready" if self._initial_complete else "starting",
            "providers": providers,
            "provider_errors": errors,
        }

    def cancel_discovery(self) -> None:
        if self._refresh_task is not None:
            _ = self._refresh_task.cancel()
        for task in self._tasks.values():
            _ = task.cancel()

    async def stop_discovery(self) -> None:
        self.cancel_discovery()
        tasks: list[asyncio.Task[object]] = list(self._tasks.values())
        if self._refresh_task is not None:
            tasks.append(self._refresh_task)
        await asyncio.gather(*tasks, return_exceptions=True)
