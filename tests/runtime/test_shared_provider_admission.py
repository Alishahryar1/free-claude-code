"""Admission protections survive replacement of their provider clients."""

import asyncio
import json
from unittest.mock import AsyncMock

import httpx
import httpx2
import pytest

from free_claude_code.config.constants import PROVIDER_MAX_ATTEMPTS_DEFAULT
from free_claude_code.config.loader import settings_from_env
from free_claude_code.config.settings import Settings
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.history_replay import HistoryMode
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.admission import ProviderOperationKind
from free_claude_code.providers.admission_policy import ProviderAdmissionLimits
from free_claude_code.providers.admission_registry import ProviderAdmissionRegistry
from free_claude_code.providers.base import BaseProvider
from free_claude_code.providers.history_negotiation import HistoryKey, HistoryModeCache
from free_claude_code.providers.nvidia_nim import NvidiaNimProvider
from free_claude_code.runtime.provider_manager import (
    ProviderGenerationLease,
    ProviderRuntimeManager,
)
from tests.assertions import cancel_pending
from tests.provider_calls import provider_call
from tests.providers.admission_support import (
    capture_bindings,
    capture_timers,
    http_status_error,
    open_generation_attempt,
)
from tests.providers.history_support import events_for, saved_reply
from tests.providers.http_support import mock_provider_http
from tests.providers.messages_support import messages_sse
from tests.providers.test_readable_history_negotiation import readable_history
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
@pytest.mark.parametrize(
    ("kind", "protocol"),
    [
        ("nvidia_nim", "chat"),
        ("anthropic", "messages"),
        ("openai_chat", "chat"),
        ("openai_responses", "responses"),
        ("anthropic_messages", "messages"),
    ],
)
@pytest.mark.parametrize("accepted", [HistoryMode.CURRENT, HistoryMode.NONE])
async def test_history_mode_survives_key_replacement_but_clears_on_close(
    accepted: HistoryMode,
    kind: str,
    protocol: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.config.test_custom_providers import definition

    def configure(key: str) -> Settings:
        if kind == "anthropic":
            return settings_from_env(
                {"ANTHROPIC_API_KEY": key, "PROVIDER_RATE_LIMIT": 100}
            )
        if kind == "nvidia_nim":
            return settings_from_env(
                {"NVIDIA_NIM_API_KEY": key, "PROVIDER_RATE_LIMIT": 100}
            )
        return settings_from_env(
            {
                "FCC_CUSTOM_PROVIDERS": (definition(api_format=kind, api_key=key),),
                "PROVIDER_RATE_LIMIT": 100,
            }
        )

    settings = configure("first-key")
    provider_id = (
        kind
        if kind in {"nvidia_nim", "anthropic"}
        else settings.custom_providers[0].provider_id
    )
    thoughts: list[list[str]] = []

    def respond(
        request: httpx.Request | httpx2.Request,
    ) -> tuple[int, JsonObject | bytes]:
        if request.method == "GET":
            return 200, {"id": "model", "data": []}
        sent = [text for text in ("Old", "New") if text.encode() in request.content]
        thoughts.append(sent)
        if "Old" in sent or (accepted is HistoryMode.NONE and "New" in sent):
            return 400, {
                "error": {"type": "invalid_request_error", "message": "Rejected"}
            }
        events = events_for(protocol)
        if protocol == "chat":
            return 200, "".join(
                f"data: {json.dumps(event)}\n\n" for event in events
            ).encode()
        return 200, messages_sse(*events)

    updates: list[tuple[HistoryModeCache, HistoryKey]] = []
    update = HistoryModeCache.update

    def remember(
        cache: HistoryModeCache,
        key: HistoryKey,
        revision: int,
        mode: HistoryMode | None,
    ) -> int | None:
        updates.append((cache, key))
        return update(cache, key, revision, mode)

    async def send(provider: BaseProvider) -> None:
        request = MessagesRequest.model_validate(
            {"model": "model", "messages": readable_history()}
        )
        await saved_reply(
            provider.stream_messages(request, provider_call("model")), "messages"
        )

    monkeypatch.setattr(HistoryModeCache, "update", remember)
    mock_provider_http(monkeypatch, respond)
    manager = ProviderRuntimeManager(settings)
    old_lease = await manager.acquire()
    new_lease = None
    try:
        old = await old_lease.resolve_provider(provider_id)
        await send(old)
        expected = [["Old", "New"], ["New"]]
        if accepted is HistoryMode.NONE:
            expected.append([])
        assert thoughts == expected
        ((cache, key),) = updates
        assert cache.read(key).mode is accepted

        await manager.replace(configure("second-key"), commit=AsyncMock())
        new_lease = await manager.acquire()
        new = await new_lease.resolve_provider(provider_id)
        assert new is not old
        await send(new)
        assert thoughts == [*expected, expected[-1]]
        assert updates == [(cache, key), (cache, key)]
    finally:
        await old_lease.release()
        if new_lease is not None:
            await new_lease.release()
        await manager.close()
    assert cache.read(key).mode is None
