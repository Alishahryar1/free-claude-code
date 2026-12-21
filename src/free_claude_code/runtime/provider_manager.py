"""Single-owner provider generations and progressively available model metadata."""

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import ClassVar, Protocol

from loguru import logger

from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.application.model_metadata import (
    ProviderModelInfo,
    ProviderModelRefreshResult,
)
from free_claude_code.application.ports import (
    ModelCatalogPort,
    ModelCatalogRefresh,
    ModelCatalogSnapshot,
)
from free_claude_code.application.readiness import InitializationWait
from free_claude_code.config.model_refs import split_provider_model_ref
from free_claude_code.config.provider_catalog import (
    PROVIDER_CATALOG,
    ProviderDescriptor,
)
from free_claude_code.config.settings import Settings
from free_claude_code.core.async_tasks import run_sync_owned
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.text import text_or
from free_claude_code.core.trace import trace_event
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.admission_registry import ProviderAdmissionRegistry
from free_claude_code.providers.base import BaseProvider
from free_claude_code.providers.history_negotiation import HistoryModeCache
from free_claude_code.providers.runtime.discovery import (
    model_cache_provider_ids_for_settings,
)
from free_claude_code.providers.runtime.model_cache import ProviderModelCache
from free_claude_code.providers.runtime.runtime import ProviderRuntime

from .provider_generation import ProviderGeneration, RuntimeReadiness

ProviderRuntimeFactory = Callable[
    [Settings, ProviderAdmissionRegistry, HistoryModeCache], ProviderRuntime
]
ConnectedProviderIds = Callable[[], tuple[str, ...]]
CommitConfig = Callable[[], Awaitable[None]]


def local_api_base(settings: Settings, descriptor: ProviderDescriptor) -> str | None:
    """Return the API base a local provider's adapter calls."""
    url = text_or(
        settings.providers[descriptor.provider_id].base_url, descriptor.default_base_url
    )
    return descriptor.api_base(url) if url is not None else None


def _local_endpoint(
    settings: Settings, descriptor: ProviderDescriptor
) -> tuple[str | None, str | None]:
    return (
        local_api_base(settings, descriptor),
        settings.providers[descriptor.provider_id].proxy,
    )


class ModelCatalogPublisher(Protocol):
    """Publish a frozen model inventory without reading loop-owned mutable state."""

    def publish(self, runtime: ModelCatalogPort) -> None: ...


@dataclass(slots=True, eq=False)
class _GenerationRecord:
    """Manager-owned lifetime and publication state for one generation."""

    generation: ProviderGeneration
    active_leases: int = 0
    retired: bool = False
    closed: bool = False
    drained: asyncio.Event = field(default_factory=asyncio.Event)
    replaced: asyncio.Event = field(default_factory=asyncio.Event)
    cleanup_task: asyncio.Task[bool] | None = None
    file_state: str = "starting"

    def __post_init__(self) -> None:
        self.drained.set()

    @property
    def generation_id(self) -> int:
        return self.generation.generation_id


class _RequestGeneration(Protocol):
    """The operations available to a request pinned to this generation."""

    @property
    def generation_id(self) -> int: ...

    @property
    def settings(self) -> Settings: ...

    def is_provider_cached(self, provider_id: str, api_key_number: int) -> bool: ...

    async def wait_for_token_estimation(self, wait: InitializationWait) -> None: ...

    async def resolve_provider(
        self, provider_id: str, api_key_number: int, wait: InitializationWait
    ) -> BaseProvider: ...

    def provider_infos(self, provider_id: str) -> tuple[ProviderModelInfo, ...]: ...


class ProviderGenerationLease:
    """Retain one generation and freeze metadata only after its provider is ready."""

    def __init__(
        self, generation: _RequestGeneration, release: Callable[[], Awaitable[None]]
    ) -> None:
        self._generation = generation
        self._release: Callable[[], Awaitable[None]] | None = release
        self._wait = InitializationWait()
        self._model_infos: dict[str, dict[str, ProviderModelInfo]] = {}

    @property
    def generation_id(self) -> int:
        return self._generation.generation_id

    @property
    def settings(self) -> Settings:
        return self._generation.settings

    def is_provider_cached(self, provider_id: str, api_key_number: int = 1) -> bool:
        return self._generation.is_provider_cached(provider_id, api_key_number)

    async def wait_for_token_estimation(self) -> None:
        await self._generation.wait_for_token_estimation(self._wait)

    async def resolve_provider(
        self, provider_id: str, api_key_number: int = 1
    ) -> BaseProvider:
        provider = await self._generation.resolve_provider(
            provider_id, api_key_number, self._wait
        )
        if provider_id not in self._model_infos:
            self._model_infos[provider_id] = {
                info.model_id: replace(info, model_id=f"{provider_id}/{info.model_id}")
                for info in self._generation.provider_infos(provider_id)
            }
        return provider

    def model_info(self, provider_id: str, model_id: str) -> ProviderModelInfo | None:
        return self._model_infos.get(provider_id, {}).get(model_id)

    async def release(self) -> None:
        release, self._release = self._release, None
        if release is not None:
            await release()

    async def __aenter__(self) -> ProviderGenerationLease:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.release()


class ProviderRuntimeManager:
    """Own provider lifetimes, shared initialization and current catalog publication."""

    _generation_type: ClassVar[type[ProviderGeneration]] = ProviderGeneration

    def __init__(
        self,
        settings: Settings,
        *,
        runtime_factory: ProviderRuntimeFactory = ProviderRuntime,
        connected_provider_ids: ConnectedProviderIds = tuple,
        model_catalog_publisher: ModelCatalogPublisher | None = None,
    ) -> None:
        self._runtime_factory = runtime_factory
        self._history_cache = HistoryModeCache()
        self._admission_registry = ProviderAdmissionRegistry(
            ProviderAdmissionLimits.from_settings(settings)
        )
        self._connected_provider_ids = connected_provider_ids
        self._model_catalog_publisher = model_catalog_publisher
        self._catalog_changed: Callable[[], None] | None = None
        self._replace_lock = asyncio.Lock()
        self._publication_lock = asyncio.Lock()
        self._close_lock = asyncio.Lock()
        self._next_generation_id = 2
        self._retired: dict[int, _GenerationRecord] = {}
        self._unpublished: set[ProviderRuntime] = set()
        self._publication_task: asyncio.Task[None] | None = None
        self._published_version: tuple[int, int] | None = None
        self._readiness = RuntimeReadiness()
        self._catalog_revision = 0
        self._closed = False
        self._current = self._new_generation(
            1,
            runtime_factory(settings, self._admission_registry, self._history_cache),
            ProviderModelCache(
                model_cache_provider_ids_for_settings(
                    settings, connected_provider_ids()
                )
            ),
        )
        self._trace_published(self._current, previous=None, reason="startup")

    def _new_generation(
        self, generation_id: int, runtime: ProviderRuntime, cache: ProviderModelCache
    ) -> _GenerationRecord:
        return _GenerationRecord(
            self._generation_type(
                generation_id, runtime, cache, self._readiness, self._inventory_changed
            )
        )

    @property
    def current_generation_id(self) -> int:
        return self._current.generation_id

    def set_catalog_changed_callback(self, callback: Callable[[], None] | None) -> None:
        """Register a nonblocking notification for application-owned consumers."""
        self._catalog_changed = callback

    def _retain_current(self) -> _GenerationRecord:
        self._readiness.ensure_open()
        record = self._current
        record.active_leases += 1
        record.drained.clear()
        return record

    async def acquire(self) -> ProviderGenerationLease:
        record = self._retain_current()
        return ProviderGenerationLease(
            record.generation, partial(self._release, record)
        )

    def current_settings(self) -> Settings:
        return self._current.generation.settings

    def _synchronize_model_cache_scope(self) -> None:
        self._current.generation.cache.set_available_providers(
            model_cache_provider_ids_for_settings(
                self._current.generation.settings, self._connected_provider_ids()
            )
        )

    def cached_model_ids(self) -> dict[str, frozenset[str]]:
        self._synchronize_model_cache_scope()
        return self._current.generation.cache.cached_model_ids()

    def cached_model_info(
        self, provider_id: str, model_id: str
    ) -> ProviderModelInfo | None:
        self._synchronize_model_cache_scope()
        return self._current.generation.cache.cached_model_info(provider_id, model_id)

    def cached_prefixed_model_infos(self) -> tuple[ProviderModelInfo, ...]:
        self._synchronize_model_cache_scope()
        return self._current.generation.cache.cached_prefixed_model_infos()

    def catalog_snapshot(self) -> ModelCatalogSnapshot:
        self._readiness.ensure_open()
        self._synchronize_model_cache_scope()
        return self._current.generation.snapshot()

    def cache_model_infos(
        self, provider_id: str, model_infos: Iterable[ProviderModelInfo]
    ) -> None:
        self._current.generation.cache_model_infos(provider_id, model_infos)

    def _start_pass(
        self, *, refresh: bool = False
    ) -> asyncio.Task[tuple[ProviderModelRefreshResult, ...]]:
        generation = self._current.generation
        if not generation.catalog_started:
            generation.begin_catalog(self._connected_provider_ids())
            self._catalog_updated()
        elif refresh and self._published_version != (
            generation.generation_id,
            self._catalog_revision,
        ):
            _ = self._request_publication()
        return generation.start_pass(refresh=refresh)

    def start_model_list_refresh(self) -> None:
        _ = self._readiness.start_encoder()
        _ = self._start_pass()

    async def refresh_model_list_cache(self) -> ModelCatalogRefresh:
        self._readiness.ensure_open()
        record = None
        try:
            async with self._replace_lock:
                record = self._retain_current()
                task = self._start_pass(refresh=True)
            results = await asyncio.shield(task)
            if record is self._current:
                self._synchronize_model_cache_scope()
            return ModelCatalogRefresh(record.generation.snapshot(), results)
        finally:
            if record is not None:
                await self._release(record)

    async def refresh_provider(self, provider_id: str) -> ProviderModelRefreshResult:
        record = self._retain_current()
        try:
            return await record.generation.refresh_provider(provider_id)
        finally:
            await self._release(record)

    async def wait_for_model_catalog(self, model: str) -> ModelCatalogSnapshot:
        """Wait only for a selection's metadata, following settings replacement."""
        wait = InitializationWait()
        while True:
            snapshot = self.catalog_snapshot()
            try:
                provider_id, _ = split_provider_model_ref(model)
            except ValueError:
                return snapshot
            record = self._current
            generation = record.generation
            if provider_id not in generation.discovery_ids(
                self._connected_provider_ids()
            ):
                return snapshot
            if (task := generation.pending_discovery(provider_id)) is not None:
                try:
                    await self._wait_for_catalog_work(record, task, wait)
                except ApplicationUnavailableError:
                    if record is self._current:
                        raise
                    continue
            if record is self._current:
                return self.catalog_snapshot()

    async def _wait_for_catalog_work[T](
        self,
        record: _GenerationRecord,
        task: asyncio.Task[T],
        wait: InitializationWait,
    ) -> None:
        if record is not self._current:
            return
        if task.done():
            await wait.wait(task)
            return
        replaced = asyncio.create_task(record.replaced.wait())
        settled = asyncio.create_task(
            asyncio.wait((task, replaced), return_when=asyncio.FIRST_COMPLETED)
        )
        try:
            await wait.wait(settled)
            if record is self._current:
                await wait.wait(task)
        finally:
            # These waits belong to the caller; discovery belongs to its generation.
            _ = settled.cancel()
            _ = replaced.cancel()
            await asyncio.gather(settled, replaced, return_exceptions=True)

    async def wait_for_catalog_file(self, wait: InitializationWait) -> tuple[int, int]:
        while True:
            self._readiness.ensure_open()
            record = self._current
            version = (record.generation_id, self._catalog_revision)
            if self._published_version != version:
                try:
                    await self._wait_for_catalog_work(
                        record, self._request_publication(), wait
                    )
                except ApplicationUnavailableError:
                    if record is self._current:
                        raise
                    continue
            if record is not self._current:
                continue
            if record.file_state == "failed":
                raise ApplicationUnavailableError(
                    "Could not publish the Codex model catalog. Check file permissions and retry."
                )
            if self._published_version == (
                record.generation_id,
                self._catalog_revision,
            ):
                return self._published_version

    def catalog_status(self) -> JsonObject:
        record = self._current
        return {
            "generation_id": record.generation_id,
            "catalog_revision": self._catalog_revision,
            "catalog_file": record.file_state,
            **record.generation.discovery_status(),
        }

    async def connected_provider_changed(
        self, provider_id: str, *, connected: bool
    ) -> None:
        async with self._replace_lock, self._publication_lock:
            self._readiness.ensure_open()
            _ = self._start_pass()
            await self._current.generation.connected_provider_changed(
                provider_id, connected=connected
            )
            self._inventory_changed()

    def _inventory_changed(self) -> None:
        self._catalog_revision += 1
        self._catalog_updated()

    def _catalog_updated(self) -> None:
        if self._readiness.closing or not self._current.generation.catalog_started:
            return
        _ = self._request_publication()
        if self._catalog_changed is not None and not self._readiness.closing:
            self._catalog_changed()

    def _request_publication(self) -> asyncio.Task[None]:
        self._current.file_state = "starting"
        if self._publication_task is None or self._publication_task.done():
            self._publication_task = asyncio.create_task(
                self._publish_catalog(), name="fcc-model-catalog"
            )
        return self._publication_task

    async def _publish_catalog(self) -> None:
        while not self._readiness.closing:
            async with self._publication_lock:
                if self._readiness.closing:
                    return
                record = self._current
                version = (record.generation_id, self._catalog_revision)
                try:
                    publisher = self._model_catalog_publisher
                    if publisher is not None and self._published_version != version:
                        snapshot = record.generation.snapshot()
                        await run_sync_owned(partial(publisher.publish, snapshot))
                except Exception as exc:
                    record.file_state = "failed"
                    logger.warning(
                        "Model catalog publication failed: exc_type={}",
                        type(exc).__name__,
                    )
                    if version[1] == self._catalog_revision:
                        return
                else:
                    self._published_version = version
                    if version[1] == self._catalog_revision:
                        record.file_state = "ready"
                        return
                record.file_state = "starting"

    async def replace(
        self, settings: Settings, *, commit: CommitConfig, reason: str = "admin_apply"
    ) -> int:
        async with self._replace_lock:
            self._readiness.ensure_open()
            await self._retry_unpublished_cleanup()
            limits = ProviderAdmissionLimits.from_settings(settings)
            candidate_id = self._next_generation_id
            candidate_runtime: ProviderRuntime | None = None
            try:
                candidate_runtime = self._runtime_factory(
                    settings, self._admission_registry, self._history_cache
                )
                await commit()
            except BaseException as exc:
                trace_event(
                    stage="runtime",
                    event="provider_generation.replace_failed",
                    source="runtime",
                    current_generation_id=self._current.generation_id,
                    candidate_generation_id=candidate_id,
                    reason=reason,
                    exc_type=type(exc).__name__,
                )
                if candidate_runtime is not None:
                    await self._cleanup_unpublished(candidate_runtime)
                raise
            self._next_generation_id += 1
            assert candidate_runtime is not None
            async with self._publication_lock:
                previous = self._current
                cache = previous.generation.cache.copy(
                    model_cache_provider_ids_for_settings(
                        settings, self._connected_provider_ids()
                    )
                )
                for provider_id in cache.cached_model_ids():
                    descriptor = PROVIDER_CATALOG.get(provider_id)
                    if (
                        descriptor is not None
                        and descriptor.local
                        and _local_endpoint(previous.generation.settings, descriptor)
                        != _local_endpoint(settings, descriptor)
                    ):
                        cache.remove_provider(provider_id)
                        cache.add_provider(provider_id)
                for definition in settings.custom_providers:
                    old = previous.generation.settings.custom_provider(
                        definition.provider_id
                    )
                    if old is None or not definition.same_inventory(old):
                        cache.remove_provider(definition.provider_id)
                        cache.add_provider(definition.provider_id)
                candidate = self._new_generation(candidate_id, candidate_runtime, cache)
                self._admission_registry.reconfigure(limits)
                self._current = candidate
                self._catalog_revision += 1
                previous.replaced.set()
                self._retire(previous)
                self._trace_published(candidate, previous=previous, reason=reason)
                self._trace_retired(previous, reason=reason)
                if not self._readiness.closing:
                    _ = self._start_pass()
            if previous.active_leases == 0:
                await self._close_generation(previous)
            return candidate.generation_id

    def _retire(self, record: _GenerationRecord) -> None:
        record.generation.detach()
        record.retired = True
        self._retired[record.generation_id] = record

    def begin_shutdown(self) -> None:
        self._readiness.begin_shutdown()
        self._current.generation.detach()
        for record in (self._current, *self._retired.values()):
            record.generation.cancel_discovery()

    async def close(self) -> None:
        async with self._close_lock:
            if self._closed:
                return
            self.begin_shutdown()
            async with self._replace_lock:
                current = self._current
                if not current.retired:
                    self._retire(current)
                    self._trace_retired(current, reason="shutdown")
                generations = tuple(self._retired.values())
            await asyncio.gather(*(g.generation.stop_discovery() for g in generations))
            if self._publication_task is not None:
                await asyncio.gather(self._publication_task, return_exceptions=True)
            await self._readiness.stop_encoder()
            await asyncio.gather(*(g.drained.wait() for g in generations))
            generation_results = await asyncio.gather(
                *(self._close_generation(g) for g in generations)
            )
            unpublished_closed = await self._retry_unpublished_cleanup()
            if not all(generation_results) or not unpublished_closed:
                raise RuntimeError("One or more provider runtimes failed to close.")
            self._current.generation.cache.clear()
            self._admission_registry.close()
            self._history_cache.clear()
            self._closed = True

    def _prune_admission(self) -> None:
        runtimes = (
            self._current.generation.runtime,
            *(record.generation.runtime for record in self._retired.values()),
            *self._unpublished,
        )
        self._admission_registry.retain_custom(
            definition.provider_id
            for runtime in runtimes
            for definition in runtime.settings.custom_providers
        )

    async def _release(self, record: _GenerationRecord) -> None:
        record.active_leases -= 1
        if record.active_leases == 0:
            record.drained.set()
            if record.retired and not self._readiness.closing:
                await self._close_generation(record)

    async def _cleanup_unpublished(self, runtime: ProviderRuntime) -> bool:
        self._unpublished.add(runtime)
        try:
            await runtime.cleanup()
        except Exception as exc:
            logger.warning(
                "Unpublished provider generation cleanup failed: exc_type={}",
                type(exc).__name__,
            )
            return False
        self._unpublished.discard(runtime)
        self._prune_admission()
        return True

    async def _retry_unpublished_cleanup(self) -> bool:
        all_closed = True
        for runtime in tuple(self._unpublished):
            if not await self._cleanup_unpublished(runtime):
                all_closed = False
        return all_closed

    async def _close_generation(self, record: _GenerationRecord) -> bool:
        if record.closed:
            return True
        if record.active_leases != 0:
            return False
        task = record.cleanup_task
        if task is None:
            task = asyncio.create_task(
                self._run_generation_cleanup(record),
                name=f"provider-generation-cleanup-{record.generation_id}",
            )
            record.cleanup_task = task
        return await asyncio.shield(task)

    async def _run_generation_cleanup(self, record: _GenerationRecord) -> bool:
        task = asyncio.current_task()
        try:
            try:
                await record.generation.stop_discovery()
                await record.generation.runtime.cleanup()
            except Exception as exc:
                logger.warning(
                    "Provider generation cleanup failed: generation_id={} exc_type={}",
                    record.generation_id,
                    type(exc).__name__,
                )
                return False

            record.closed = True
            _ = self._retired.pop(record.generation_id, None)
            self._prune_admission()
            trace_event(
                stage="runtime",
                event="provider_generation.closed",
                source="runtime",
                generation_id=record.generation_id,
                active_leases=record.active_leases,
                outcome="ok",
            )
            return True
        finally:
            if not record.closed and record.cleanup_task is task:
                record.cleanup_task = None

    @staticmethod
    def _trace_published(
        record: _GenerationRecord,
        *,
        previous: _GenerationRecord | None,
        reason: str,
    ) -> None:
        trace_event(
            stage="runtime",
            event="provider_generation.published",
            source="runtime",
            generation_id=record.generation_id,
            previous_generation_id=(
                previous.generation_id if previous is not None else None
            ),
            reason=reason,
        )

    @staticmethod
    def _trace_retired(record: _GenerationRecord, *, reason: str) -> None:
        trace_event(
            stage="runtime",
            event="provider_generation.retired",
            source="runtime",
            generation_id=record.generation_id,
            active_leases=record.active_leases,
            reason=reason,
        )
