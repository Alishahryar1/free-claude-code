"""Admission protections survive replacement of their provider clients."""

import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest

from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.settings import Settings
from free_claude_code.providers.admission import ProviderOperationKind
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.admission_registry import ProviderAdmissionRegistry
from free_claude_code.providers.anthropic import AnthropicProvider
from free_claude_code.providers.custom import CustomProvider
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from free_claude_code.runtime.provider_manager import (
    ProviderGenerationLease,
    ProviderRuntimeManager,
)
from tests.assertions import cancel_pending
from tests.providers.admission_support import (
    capture_bindings,
    capture_timers,
    http_status_error,
    open_generation_attempt,
)
from tests.runtime.test_provider_manager import RuntimeFactory


async def resolve_nim(lease: ProviderGenerationLease) -> NvidiaNimProvider:
    provider = await lease.resolve_provider("nvidia_nim")
    assert isinstance(provider, NvidiaNimProvider)
    return provider


@pytest.fixture
def offline_nim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        NvidiaNimProvider, "list_model_infos", AsyncMock(return_value=frozenset())
    )


@pytest.mark.asyncio
@pytest.mark.usefixtures("offline_nim")
@pytest.mark.parametrize("protection", ["concurrency", "rate", "recovery"])
async def test_replacement_cannot_bypass_existing_protection(protection: str) -> None:
    settings = settings_from_env(
        {
            "NVIDIA_NIM_API_KEY": "test-key",
            "PROVIDER_RATE_LIMIT": 1 if protection == "rate" else 1000,
            "PROVIDER_RATE_WINDOW": 60,
            "PROVIDER_MAX_CONCURRENCY": 1,
        }
    )
    manager = ProviderRuntimeManager(settings)
    old_lease = await manager.acquire()
    new_lease = None
    pending = None
    old_attempt = None
    try:
        with capture_bindings("nvidia_nim") as bindings:
            _ = await resolve_nim(old_lease)
        (old,) = bindings
        old_attempt = await old.admission.start_execution(model="model").open_attempt(
            ProviderOperationKind.GENERATION
        )
        if protection == "recovery":
            response = httpx.Response(
                503,
                headers={"retry-after": "60"},
                request=httpx.Request("POST", "https://provider.test"),
            )
            await old_attempt.fail(
                httpx.HTTPStatusError(
                    "unavailable", request=response.request, response=response
                )
            )
        else:
            await old_attempt.accept()
        if protection != "concurrency":
            await old_attempt.aclose()

        with capture_bindings("nvidia_nim") as bindings:
            await manager.replace(
                settings.model_copy(update={"log_raw_sse_events": True}),
                commit=AsyncMock(),
            )
            new_lease = await manager.acquire()
            _ = await resolve_nim(new_lease)
        (new,) = bindings
        pending = asyncio.create_task(
            new.admission.start_execution(model="model").open_attempt(
                ProviderOperationKind.GENERATION
            )
        )
        await asyncio.sleep(0)
        assert not pending.done(), f"replacement bypassed {protection}"
    finally:
        if pending is not None:
            _ = pending.cancel()
            outcomes = await asyncio.gather(pending, return_exceptions=True)
            if not isinstance(outcomes[0], BaseException):
                await outcomes[0].aclose()
        if old_attempt is not None:
            await old_attempt.aclose()
        await old_lease.release()
        if new_lease is not None:
            await new_lease.release()
        await manager.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
async def test_limits_publish_only_with_successful_settings(outcome: str) -> None:
    settings = Settings(provider_rate_limit=1000, provider_max_concurrency=1)
    factory = RuntimeFactory()
    manager = ProviderRuntimeManager(settings, runtime_factory=factory)
    controller = factory.registries[0].get("nvidia_nim")
    first = await controller.start_execution().open_attempt(
        ProviderOperationKind.GENERATION
    )
    pending = asyncio.create_task(
        controller.start_execution().open_attempt(ProviderOperationKind.GENERATION)
    )
    entered, release = asyncio.Event(), asyncio.Event()

    async def commit() -> None:
        entered.set()
        await release.wait()
        if outcome == "failure":
            raise OSError("cannot save")

    replacement = asyncio.create_task(
        manager.replace(
            settings.model_copy(update={"provider_max_concurrency": 2}), commit=commit
        )
    )
    await entered.wait()
    assert not pending.done()
    if outcome == "cancel":
        cancel_pending(replacement)
    else:
        release.set()
    results = await asyncio.gather(replacement, return_exceptions=True)
    if outcome == "success":
        assert results == [2]
        await (await asyncio.wait_for(pending, 1)).aclose()
    else:
        assert isinstance(results[0], BaseException)
        await asyncio.sleep(0)
        assert not pending.done()
        cancel_pending(pending)
        await asyncio.gather(pending, return_exceptions=True)
    await first.aclose()
    await manager.close()


@pytest.mark.asyncio
async def test_blocked_publication_keeps_old_limits_until_generation_switch() -> None:
    settings = Settings(provider_rate_limit=1000, provider_max_concurrency=1)
    factory = RuntimeFactory()
    manager = ProviderRuntimeManager(settings, runtime_factory=factory)
    controller = factory.registries[0].get("nvidia_nim")
    first = await controller.start_execution().open_attempt(
        ProviderOperationKind.GENERATION
    )
    pending = asyncio.create_task(
        controller.start_execution().open_attempt(ProviderOperationKind.GENERATION)
    )
    committed = asyncio.Event()

    async def commit() -> None:
        committed.set()

    async with manager._publication_lock:
        replacement = asyncio.create_task(
            manager.replace(
                settings.model_copy(update={"provider_max_concurrency": 2}),
                commit=commit,
            )
        )
        await committed.wait()
        assert not pending.done()
        assert manager.current_generation_id == 1
    await replacement
    await (await asyncio.wait_for(pending, 1)).aclose()
    await first.aclose()
    await manager.close()


@pytest.mark.asyncio
@pytest.mark.usefixtures("offline_nim")
async def test_old_lazy_construction_uses_current_limits_and_survives_retirement() -> (
    None
):
    settings = settings_from_env(
        {
            "NVIDIA_NIM_API_KEY": "test",
            "PROVIDER_RATE_LIMIT": 1000,
            "PROVIDER_MAX_CONCURRENCY": 1,
        }
    )
    manager = ProviderRuntimeManager(settings)
    old_lease = await manager.acquire()
    with capture_bindings("nvidia_nim") as bindings:
        await manager.replace(
            settings.model_copy(update={"provider_max_concurrency": 2}),
            commit=AsyncMock(),
        )
        new_lease = await manager.acquire()
        _ = await resolve_nim(new_lease)
        _ = await resolve_nim(old_lease)
    new, old = bindings
    assert new.controller is old.controller
    first = await old.admission.start_execution(model="model").open_attempt(
        ProviderOperationKind.GENERATION
    )
    second = await asyncio.wait_for(
        new.admission.start_execution(model="model").open_attempt(
            ProviderOperationKind.GENERATION
        ),
        1,
    )
    blocked = asyncio.create_task(
        new.admission.start_execution(model="model").open_attempt(
            ProviderOperationKind.GENERATION
        )
    )
    await asyncio.sleep(0)
    assert not blocked.done()
    cancel_pending(blocked)
    await asyncio.gather(blocked, return_exceptions=True)
    await first.aclose()
    await second.aclose()
    await old_lease.release()
    await asyncio.wait_for(
        new.admission.start_execution(model="model").run_call(
            AsyncMock(return_value="ok"),
            operation_kind=ProviderOperationKind.GENERATION,
        ),
        1,
    )
    await new_lease.release()
    await manager.close()


@pytest.mark.asyncio
async def test_separate_provider_ids_and_managers_have_independent_capacity() -> None:
    limits = ProviderAdmissionLimits(1, 60, 1, PROVIDER_MAX_ATTEMPTS_DEFAULT)
    registry = ProviderAdmissionRegistry(limits)
    other = ProviderAdmissionRegistry(limits)
    attempts = []
    for owner, provider in [(registry, "one"), (registry, "two"), (other, "one")]:
        attempts.append(
            await asyncio.wait_for(
                owner.get(provider)
                .start_execution()
                .open_attempt(ProviderOperationKind.GENERATION),
                1,
            )
        )
    for attempt in attempts:
        await attempt.aclose()
    registry.close()
    other.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("retry_cleanup", [False, True])
async def test_custom_registry_entry_lives_until_retired_generation_cleanup_succeeds(
    retry_cleanup: bool,
) -> None:
    from free_claude_code.config.custom_providers import CustomProviderDefinition

    custom_id = "custom_12345678123412341234123456789abc"
    settings = Settings(
        custom_providers=(
            CustomProviderDefinition(
                provider_id=custom_id,
                display_name="Example",
                base_url="https://example.test/v1",
                api_format="openai_chat",
            ),
        )
    )
    factory = RuntimeFactory()
    manager = ProviderRuntimeManager(settings, runtime_factory=factory)
    lease = await manager.acquire()
    registry = factory.registries[0]
    controller = registry.get(custom_id)
    execution = controller.start_execution(model="model")
    attempt = await open_generation_attempt(execution)
    with capture_timers() as timers:
        await attempt.fail(http_status_error(503, retry_after="60"))
        await attempt.aclose()
        execution.abandon()
    (timer,) = timers
    await manager.replace(
        settings.model_copy(update={"custom_providers": ()}), commit=AsyncMock()
    )
    assert registry.get(custom_id) is controller
    if retry_cleanup:
        factory.runtimes[0].cleanup_error = OSError("not closed yet")
    await lease.release()
    if retry_cleanup:
        assert registry.get(custom_id) is controller
        assert not timer.handle.cancelled()
        factory.runtimes[0].cleanup_error = None
    else:
        assert registry.get(custom_id) is not controller
        assert timer.handle.cancelled()
    await manager.close()
    assert timer.handle.cancelled()
    with pytest.raises(RuntimeError, match="closed"):
        await open_generation_attempt(controller.start_execution(model="model"))
    with pytest.raises(RuntimeError, match="closed"):
        _ = registry.get("nvidia_nim")


@pytest.mark.asyncio
@pytest.mark.usefixtures("offline_nim")
async def test_history_cache_survives_settings_and_key_replacement_but_clears_on_close() -> (
    None
):
    from free_claude_code.core.history_replay import HistoryMode, ReplayOrigin
    from free_claude_code.providers.history_negotiation import HistoryNegotiation

    settings = settings_from_env(
        {"NVIDIA_NIM_API_KEY": "first-key", "PROVIDER_RATE_LIMIT": 1000000}
    )
    manager = ProviderRuntimeManager(settings)
    old_lease = await manager.acquire()
    new_lease = None
    cache = manager._history_cache
    origin = ReplayOrigin(
        "NVIDIA_NIM", "chat", "https://provider.test/v1", "first-account", "model"
    )
    body = {
        "model": "model",
        "messages": [
            {"role": "assistant", "content": "Answer", "reasoning_content": "Old"},
            {"role": "user", "content": "Next"},
        ],
    }
    state = HistoryNegotiation(cache, origin)
    _ = state.prepare(body, origin)
    assert state.rejected() is not None
    _ = state.prepare(body, origin)
    state.accepted()
    try:
        old = await resolve_nim(old_lease)
        assert old._chat._history_cache is cache
        replacement = settings_from_env(
            {"NVIDIA_NIM_API_KEY": "second-key", "PROVIDER_RATE_LIMIT": 1000000}
        )
        await manager.replace(replacement, commit=AsyncMock())
        new_lease = await manager.acquire()
        new = await resolve_nim(new_lease)
        assert old is not new
        assert new._chat._history_cache is cache
        assert (
            HistoryNegotiation(new._chat._history_cache, origin).mode
            is HistoryMode.CURRENT
        )
    finally:
        await old_lease.release()
        if new_lease is not None:
            await new_lease.release()
        await manager.close()
    assert HistoryNegotiation(cache, origin).mode is HistoryMode.ALL


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kind", ["anthropic", "openai_chat", "openai_responses", "anthropic_messages"]
)
async def test_exceptional_factories_retain_history_cache_across_replacement(
    kind: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from free_claude_code.core.history_replay import HistoryMode
    from tests.config.test_custom_providers import definition

    custom = definition(
        api_format=kind if kind != "anthropic" else "openai_chat", api_key="first"
    )
    settings = settings_from_env(
        {
            "ANTHROPIC_API_KEY": "first",
            "FCC_CUSTOM_PROVIDERS": () if kind == "anthropic" else (custom,),
        }
    )
    provider_id = "anthropic" if kind == "anthropic" else custom.provider_id
    manager = ProviderRuntimeManager(settings)
    old_lease = await manager.acquire()
    new_lease = None
    cache = manager._history_cache
    key = (provider_id, "https://provider.test", "messages", "model")
    assert cache.update(key, 0, HistoryMode.NONE) is not None
    try:
        provider_type = AnthropicProvider if kind == "anthropic" else CustomProvider
        monkeypatch.setattr(
            provider_type, "list_model_infos", AsyncMock(return_value=frozenset())
        )
        old = await old_lease.resolve_provider(provider_id)
        assert old._history_cache is cache
        replacement = settings_from_env(
            {
                "ANTHROPIC_API_KEY": "second",
                "FCC_CUSTOM_PROVIDERS": ()
                if kind == "anthropic"
                else (definition(api_format=kind, api_key="second"),),
            }
        )
        if kind != "anthropic":
            assert replacement.custom_providers[0].api_keys != custom.api_keys
        await manager.replace(replacement, commit=AsyncMock())
        new_lease = await manager.acquire()
        new = await new_lease.resolve_provider(provider_id)
        assert new is not old
        assert new._history_cache is cache
        assert new._history_cache.read(key).mode is HistoryMode.NONE
    finally:
        await old_lease.release()
        if new_lease is not None:
            await new_lease.release()
        await manager.close()
    assert cache.read(key).mode is None
