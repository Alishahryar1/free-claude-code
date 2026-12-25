import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from free_claude_code.application.code_sessions import CodeService
from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.messaging.workflow import MessagingWorkflow
from free_claude_code.runtime.application import ApplicationRuntime
from free_claude_code.runtime.configuration import ConfigurationService
from free_claude_code.runtime.provider_manager import ProviderRuntimeManager
from free_claude_code.runtime.sqlite_database import SQLiteDatabase
from tests.assertions import background_task
from tests.runtime.application_support import (
    TrackingFactory,
    TrackingMessagingRuntime,
    TrackingTranscriber,
    runtime_settings,
    start_messaging,
)


@pytest.mark.asyncio
async def test_close_cancels_both_feature_owners_before_acquiring_config_lock() -> None:
    manager = ProviderRuntimeManager(runtime_settings("nvidia_nim/model"))
    import_started = asyncio.Event()

    async def start_database() -> None:
        import_started.set()
        await asyncio.Event().wait()

    database = MagicMock(spec_set=SQLiteDatabase)
    database.start = AsyncMock(side_effect=start_database)
    database.close = AsyncMock()
    runtime = ApplicationRuntime(
        manager,
        configuration=AsyncMock(spec=ConfigurationService),
        transcriber=None,
        database=database,
    )
    close = None
    try:
        async with runtime._config_lock:
            await runtime.start()
            feature_tasks = [
                background_task(name)
                for name in (
                    "fcc-claude-vscode-update",
                    "fcc-messaging-import",
                    "fcc-messaging-startup",
                )
            ]
            await asyncio.wait_for(import_started.wait(), 5)
            assert all(not task.done() for task in feature_tasks)
            close = asyncio.create_task(runtime.close())
            results = await asyncio.wait_for(
                asyncio.gather(*feature_tasks, return_exceptions=True), 5
            )
            assert all(isinstance(result, asyncio.CancelledError) for result in results)
            assert not close.done()
            database.close.assert_not_awaited()
        assert await asyncio.wait_for(close, 5)
        database.close.assert_awaited_once()
    finally:
        if close is not None:
            await close
        await runtime.close()


@pytest.mark.asyncio
async def test_draining_runtime_rejects_new_feature_work() -> None:
    runtime = ApplicationRuntime(
        ProviderRuntimeManager(runtime_settings("nvidia_nim/model")),
        configuration=AsyncMock(spec=ConfigurationService),
        transcriber=None,
    )
    try:
        runtime.begin_shutdown()
        existing_tasks = asyncio.all_tasks()
        runtime.integrations.catalog_changed()
        with pytest.raises(ApplicationUnavailableError):
            await runtime.integrations.refresh_claude_vscode()
        with pytest.raises(ApplicationUnavailableError):
            runtime._messaging.start()
        assert asyncio.all_tasks() == existing_tasks
    finally:
        assert await runtime.close()


@pytest.mark.asyncio
async def test_failed_messaging_drain_retains_shared_dependencies_until_retry() -> None:
    events = []
    factory = TrackingFactory()
    manager = ProviderRuntimeManager(
        runtime_settings("nvidia_nim/model").model_copy(
            update={"messaging_platform": "telegram"}
        ),
        runtime_factory=factory,
    )
    code = MagicMock(spec_set=CodeService)
    database = MagicMock(spec_set=SQLiteDatabase)
    code.close = AsyncMock(side_effect=lambda: events.append("code.close"))
    database.close = AsyncMock(side_effect=lambda: events.append("database.close"))
    transcriber = TrackingTranscriber(events)
    runtime = ApplicationRuntime(
        manager,
        configuration=AsyncMock(spec=ConfigurationService),
        transcriber=transcriber,
        database=database,
        code_service=code,
    )
    await start_messaging(
        runtime,
        TrackingMessagingRuntime(events, fail_quiesce_once=True),
        MagicMock(spec=MessagingWorkflow),
    )
    try:
        assert not await runtime.close()
        assert not runtime.is_closed
        code.close.assert_not_awaited()
        database.close.assert_not_awaited()
        assert transcriber.close_calls == 0
        assert factory.runtimes[0].cleanup_calls == 0
        assert await runtime.close()
        assert events == [
            "messaging.quiesce",
            "messaging.quiesce",
            "messaging.close",
            "code.close",
            "database.close",
            "transcriber.close",
        ]
        assert factory.runtimes[0].cleanup_calls == 1
    finally:
        await runtime.close()
