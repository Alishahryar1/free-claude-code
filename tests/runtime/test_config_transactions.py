import asyncio
import threading
from collections.abc import Mapping
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.config.admin.credentials import CredentialSubmission
from free_claude_code.config.admin.persistence import PreparedAdminUpdate
from free_claude_code.config.loader import ManagedConfigSnapshot, ManagedConfigStore
from free_claude_code.config.settings import Settings
from free_claude_code.core.json_types import JsonObject
from free_claude_code.harnesses import claude_integration
from free_claude_code.providers.credential_validation import CredentialCheck
from free_claude_code.runtime.application import ApplicationRuntime
from free_claude_code.runtime.configuration import ConfigurationService
from free_claude_code.runtime.provider_manager import ProviderRuntimeManager
from tests.assertions import cancel_and_assert_cancelled, cancel_pending
from tests.runtime.application_support import (
    TrackingFactory,
    prepared_update,
    runtime_settings,
)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_writer", [False, True])
async def test_integration_write_finishes_before_configuration_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_writer: bool
) -> None:
    factory = TrackingFactory()
    manager = ProviderRuntimeManager(
        runtime_settings("nvidia_nim/old"), runtime_factory=factory
    )
    prepared = prepared_update(runtime_settings("nvidia_nim/new"), tmp_path)
    configuration = MagicMock(spec_set=ConfigurationService)
    configuration.prepare = AsyncMock(return_value=prepared)
    configuration.commit = AsyncMock(return_value=prepared.applied_response())
    runtime = ApplicationRuntime(manager, configuration=configuration, transcriber=None)
    entered, release = threading.Event(), threading.Event()
    apply_started = asyncio.Event()
    configure = claude_integration.configure

    def held(
        path: Path, proxy_root_url: str, auth_token: str, connected: bool | None = None
    ) -> JsonObject:
        entered.set()
        assert release.wait(5)
        return configure(path, proxy_root_url, auth_token, connected)

    async def apply_config() -> JsonObject:
        apply_started.set()
        return await runtime.apply_admin_config({})

    monkeypatch.setattr(claude_integration, "configure", held)
    monkeypatch.setattr(
        "free_claude_code.runtime.application.check_credentials",
        AsyncMock(return_value=()),
    )
    writer = asyncio.create_task(runtime.integrations.connect_claude_vscode())
    apply = None
    try:
        assert await asyncio.to_thread(entered.wait, 5)
        if cancel_writer:
            cancel_pending(writer)
        apply = asyncio.create_task(apply_config())
        await asyncio.wait_for(apply_started.wait(), 5)
        configuration.prepare.assert_awaited_once()
        configuration.commit.assert_not_awaited()
        assert manager.current_generation_id == 1
        assert not writer.done()
        release.set()
        if cancel_writer:
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(writer, 5)
        else:
            assert (await asyncio.wait_for(writer, 5))["connected"] is True
        assert (await asyncio.wait_for(apply, 5))["applied"] is True
        assert manager.current_generation_id == 2
    finally:
        release.set()
        await asyncio.gather(
            writer, *([apply] if apply is not None else []), return_exceptions=True
        )
        await runtime.close()


@pytest.mark.asyncio
async def test_credential_validation_does_not_block_integrations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manager = ProviderRuntimeManager(runtime_settings("nvidia_nim/old"))
    prepared = prepared_update(runtime_settings("nvidia_nim/new"), tmp_path)
    configuration = MagicMock(spec_set=ConfigurationService)
    configuration.prepare = AsyncMock(return_value=prepared)
    configuration.commit = AsyncMock()
    runtime = ApplicationRuntime(manager, configuration=configuration, transcriber=None)
    entered, release = asyncio.Event(), asyncio.Event()

    async def check(
        _settings: Settings, _submissions: tuple[CredentialSubmission, ...]
    ) -> tuple[CredentialCheck, ...]:
        entered.set()
        await release.wait()
        return ()

    monkeypatch.setattr("free_claude_code.runtime.application.check_credentials", check)
    apply = asyncio.create_task(runtime.apply_admin_config({}))
    try:
        await asyncio.wait_for(entered.wait(), 1)
        assert (
            await asyncio.wait_for(runtime.integrations.connect_claude_vscode(), 1)
        )["connected"] is True
        assert not apply.done()
        configuration.commit.assert_not_awaited()
    finally:
        _ = apply.cancel()
        await asyncio.gather(apply, return_exceptions=True)
        await runtime.close()


@pytest.mark.asyncio
async def test_awaitable_restart_callback_is_not_executed_under_apply_lock(
    tmp_path: Path,
) -> None:
    manager = ProviderRuntimeManager(runtime_settings("nvidia_nim/old"))
    prepared = prepared_update(
        runtime_settings("nvidia_nim/old", port=9090),
        tmp_path,
        pending_fields=("PORT",),
    )
    configuration = MagicMock(spec_set=ConfigurationService)
    configuration.prepare = AsyncMock(return_value=prepared)
    configuration.commit = AsyncMock(return_value=prepared.applied_response())
    configuration.admin_values = AsyncMock(return_value={})
    callback_tasks = []

    async def close_on_restart() -> None:
        task = asyncio.current_task()
        assert task is not None
        callback_tasks.append(task)
        await runtime.close()

    # A dynamically supplied callback can evade static checking by returning a coroutine.
    callback = MagicMock(side_effect=close_on_restart)
    runtime = ApplicationRuntime(
        manager,
        configuration=configuration,
        transcriber=None,
        restart_callback=callback,
    )
    with patch(
        "free_claude_code.runtime.application.check_credentials",
        AsyncMock(return_value=()),
    ):
        apply = asyncio.create_task(runtime.apply_admin_config({"PORT": "9090"}))
        try:
            done, _ = await asyncio.wait({apply}, timeout=2)
            assert apply in done, "restart callback deadlocked with runtime.close"
            result = apply.result()
            assert result["applied"] is True
            restart = result["restart"]
            assert isinstance(restart, dict)
            assert restart["automatic"] is False
            assert (await runtime.admin_status())["pending_fields"] == ["PORT"]
            assert callback_tasks == []
            callback.assert_called_once_with()
        finally:
            for task in callback_tasks:
                _ = task.cancel()
            _ = apply.cancel()
            await asyncio.gather(apply, return_exceptions=True)
            await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("pending", [(), ("PORT",)])
@pytest.mark.parametrize("fail", [False, True])
async def test_cancelled_commit_settles_before_shutdown(
    tmp_path: Path, pending: tuple[str, ...], fail: bool
) -> None:
    factory = TrackingFactory()
    manager = ProviderRuntimeManager(
        runtime_settings("nvidia_nim/old"), runtime_factory=factory
    )
    prepared = prepared_update(
        runtime_settings("nvidia_nim/new"), tmp_path, pending_fields=pending
    )
    entered, release = asyncio.Event(), asyncio.Event()

    async def commit(update: PreparedAdminUpdate) -> JsonObject:
        entered.set()
        await release.wait()
        if fail:
            raise OSError("disk full")
        return update.applied_response()

    configuration = MagicMock(spec_set=ConfigurationService)
    configuration.prepare = AsyncMock(return_value=prepared)
    configuration.commit = AsyncMock(side_effect=commit)
    restart = MagicMock(return_value=None)
    runtime = ApplicationRuntime(
        manager, configuration=configuration, transcriber=None, restart_callback=restart
    )
    with patch(
        "free_claude_code.runtime.application.check_credentials",
        AsyncMock(return_value=()),
    ):
        apply = asyncio.create_task(runtime.apply_admin_config({}))
        await asyncio.wait_for(entered.wait(), 5)
        cancel_pending(apply)
        await asyncio.sleep(0)
        cancel_pending(apply)
        close = asyncio.create_task(runtime.close())
        await asyncio.sleep(0)
        assert not apply.done()
        assert not close.done()
        assert factory.runtimes[0].cleanup_calls == 0
        release.set()
        with pytest.raises(asyncio.CancelledError) as error:
            await asyncio.wait_for(apply, 5)
        if fail:
            assert isinstance(error.value.__cause__, OSError)
        assert manager.current_generation_id == (
            2 if len(pending) == 0 and not fail else 1
        )
        assert restart.call_count == (1 if len(pending) > 0 and not fail else 0)
        assert await asyncio.wait_for(close, 5)
        with pytest.raises(ApplicationUnavailableError):
            await runtime.apply_admin_config({})
    configuration.commit.assert_awaited_once_with(prepared)


@pytest.mark.asyncio
@pytest.mark.parametrize("restart_required", [False, True])
@pytest.mark.parametrize("cancel_during_apply", [False, True])
@pytest.mark.parametrize("previous_cancellation", [False, True])
async def test_cancellation_at_finalization_handoff_prevents_persistence(
    monkeypatch: pytest.MonkeyPatch,
    restart_required: bool,
    cancel_during_apply: bool,
    previous_cancellation: bool,
) -> None:
    monkeypatch.delenv("MODEL", raising=False)
    monkeypatch.delenv("PORT", raising=False)
    store = ManagedConfigStore()
    store.initialize()
    initial = store.read()
    original_bytes = initial.path.read_bytes()
    factory = TrackingFactory()
    manager = ProviderRuntimeManager(initial.settings, runtime_factory=factory)
    restart = MagicMock(return_value=None)
    runtime = ApplicationRuntime(
        manager,
        configuration=ConfigurationService(store),
        transcriber=None,
        restart_callback=restart,
    )
    updates = {"PORT": "8123"} if restart_required else {"MODEL": "nvidia_nim/new"}

    async def run_apply() -> JsonObject:
        if previous_cancellation:
            caller = asyncio.current_task()
            assert caller is not None
            cancel_pending(caller)
            with pytest.raises(asyncio.CancelledError):
                await asyncio.sleep(0)
        return await runtime.apply_admin_config(updates)

    async def check_credentials(
        _settings: Settings, _submissions: tuple[CredentialSubmission, ...]
    ) -> tuple[CredentialCheck, ...]:
        if cancel_during_apply:
            # Queue cancellation before finalization, with the caller's wakeup after it.
            _ = asyncio.get_running_loop().call_soon(apply.cancel)
        return ()

    with (
        patch(
            "free_claude_code.runtime.application.check_credentials", check_credentials
        ),
        patch.object(manager, "_start_pass"),
        patch.object(store, "commit", wraps=store.commit) as commit,
    ):
        apply = asyncio.create_task(run_apply())
        try:
            if cancel_during_apply:
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(apply, 5)
                commit.assert_not_called()
                assert initial.path.read_bytes() == original_bytes
                assert manager.current_generation_id == 1
                assert (await runtime.admin_status())["pending_fields"] == []
                restart.assert_not_called()
                assert all(item.cleanup_calls == 1 for item in factory.runtimes[1:])
            else:
                assert (await asyncio.wait_for(apply, 5))["applied"] is True
                commit.assert_called_once()
                assert manager.current_generation_id == (1 if restart_required else 2)
                assert restart.call_count == int(restart_required)
        finally:
            _ = apply.cancel()
            await asyncio.gather(apply, return_exceptions=True)
            await runtime.close()


@pytest.mark.asyncio
async def test_cancellation_waiting_for_replacement_does_not_persist(
    tmp_path: Path,
) -> None:
    manager = ProviderRuntimeManager(runtime_settings("nvidia_nim/old"))
    prepared = prepared_update(runtime_settings("nvidia_nim/new"), tmp_path)
    configuration = MagicMock(spec_set=ConfigurationService)
    configuration.prepare = AsyncMock(return_value=prepared)
    configuration.commit = AsyncMock()
    runtime = ApplicationRuntime(manager, configuration=configuration, transcriber=None)
    with patch(
        "free_claude_code.runtime.application.check_credentials",
        AsyncMock(return_value=()),
    ):
        committing = asyncio.Event()

        async def hold_commit() -> None:
            committing.set()
            await asyncio.Event().wait()

        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            holder = group.create_task(
                manager.replace(manager.current_settings(), commit=hold_commit)
            )
            await committing.wait()
            replace = AsyncMock(wraps=manager.replace)
            with patch.object(manager, "replace", replace):
                apply = group.create_task(runtime.apply_admin_config({}))
                while replace.await_count == 0:
                    await asyncio.sleep(0)
                await cancel_and_assert_cancelled(apply)
            await cancel_and_assert_cancelled(holder)
        configuration.commit.assert_not_awaited()
        assert manager.current_generation_id == 1
    await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("shutdown", [False, True])
async def test_worker_commit_retains_ownership_against_queued_apply(
    monkeypatch: pytest.MonkeyPatch, shutdown: bool
) -> None:
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    store = ManagedConfigStore()
    store.initialize()
    manager = ProviderRuntimeManager(runtime_settings("nvidia_nim/old"))
    restart = MagicMock(return_value=None)
    runtime = ApplicationRuntime(
        manager,
        configuration=ConfigurationService(store),
        transcriber=None,
        restart_callback=restart,
    )
    entered, release = threading.Event(), threading.Event()
    original = store.commit
    writes = []

    def blocked_commit(
        values: Mapping[str, str], expected: ManagedConfigSnapshot | None = None
    ) -> None:
        entered.set()
        assert release.wait(5)
        writes.append(values["LOG_LEVEL"])
        original(values, expected)

    async def wait_for_commit() -> None:
        while not entered.is_set():
            await asyncio.sleep(0)

    with patch.object(store, "commit", blocked_commit):
        first = asyncio.create_task(
            runtime.apply_admin_config({"LOG_LEVEL": "WARNING"})
        )
        second = None
        try:
            await asyncio.wait_for(wait_for_commit(), 5)
            cancel_pending(first)
            second = asyncio.create_task(
                runtime.apply_admin_config({"LOG_LEVEL": "ERROR"})
            )
            await asyncio.sleep(0)
            assert runtime._config_lock.locked()
            assert not second.done()
            assert writes == []
            if shutdown:
                runtime.begin_shutdown()
            cancel_pending(first)
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(first, 5)
            if shutdown:
                with pytest.raises(ApplicationUnavailableError):
                    await asyncio.wait_for(second, 5)
            else:
                assert (await asyncio.wait_for(second, 5))["applied"] is True
            assert writes == (["WARNING"] if shutdown else ["WARNING", "ERROR"])
            assert store.read().settings.log_level == writes[-1]
            assert restart.call_count == len(writes)
        finally:
            release.set()
            await asyncio.gather(
                first, *([second] if second is not None else []), return_exceptions=True
            )
            await runtime.close()
