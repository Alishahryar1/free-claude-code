"""Application runtime collaborators and prepared configuration changes."""

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import override
from unittest.mock import AsyncMock, MagicMock, patch

from free_claude_code.config.admin.persistence import PreparedAdminUpdate
from free_claude_code.config.loader import ManagedConfigSnapshot, settings_from_env
from free_claude_code.config.settings import Settings
from free_claude_code.messaging.platforms.ports import (
    InboundMessageHandler,
    MessagingPlatformComponents,
    MessagingStartupNotice,
)
from free_claude_code.providers.admission_registry import ProviderAdmissionRegistry
from free_claude_code.providers.runtime import ProviderRuntime
from free_claude_code.runtime.application import ApplicationRuntime
from free_claude_code.runtime.configuration import ConfigurationService
from free_claude_code.runtime.messaging_service import MessagingService
from free_claude_code.runtime.provider_manager import ProviderRuntimeManager
from free_claude_code.runtime.sqlite_database import SQLiteDatabase


class TrackingRuntime(ProviderRuntime):
    def __init__(
        self,
        settings: Settings,
        admission_registry: ProviderAdmissionRegistry,
        history_cache: object = None,
    ) -> None:
        super().__init__(settings, admission_registry)
        self.cleanup_calls = 0

    @override
    async def cleanup(self) -> None:
        self.cleanup_calls += 1
        await super().cleanup()


class TrackingFactory:
    def __init__(self) -> None:
        self.runtimes: list[TrackingRuntime] = []
        self.fail = False
        self.events: list[str] = []

    def __call__(
        self,
        settings: Settings,
        admission_registry: ProviderAdmissionRegistry,
        history_cache: object = None,
    ) -> ProviderRuntime:
        self.events.append(f"construct:{settings.model}")
        if self.fail:
            raise RuntimeError("candidate failed")
        runtime = TrackingRuntime(settings, admission_registry)
        self.runtimes.append(runtime)
        return runtime


class TrackingTranscriber:
    def __init__(self, events: list[str]) -> None:
        self.events = events
        self.close_calls = 0

    async def transcribe(self, file_path: Path) -> str:
        assert isinstance(file_path, Path)
        return "transcribed"

    async def close(self) -> None:
        self.close_calls += 1
        self.events.append("transcriber.close")


class TrackingMessagingRuntime:
    name = "tracking"

    def __init__(
        self,
        events: list[str],
        *,
        fail_quiesce_once: bool = False,
        fail_close_once: bool = False,
    ) -> None:
        self.events = events
        self.fail_quiesce_once = fail_quiesce_once
        self.fail_close_once = fail_close_once

    async def start(self) -> None:
        self.events.append("messaging.start")

    async def quiesce(self) -> None:
        self.events.append("messaging.quiesce")
        if self.fail_quiesce_once:
            self.fail_quiesce_once = False
            raise RuntimeError("quiesce failed")

    async def close(self) -> None:
        self.events.append("messaging.close")
        if self.fail_close_once:
            self.fail_close_once = False
            raise RuntimeError("close failed")

    def on_message(self, handler: InboundMessageHandler) -> None:
        assert callable(handler)

    @property
    def is_connected(self) -> bool:
        return True


def runtime_settings(model: str, *, port: int = 8082, **env: str) -> Settings:
    return settings_from_env({"MODEL": model, "PORT": port, **env})


def prepared_update(
    settings: Settings,
    tmp_path: Path,
    *,
    pending_fields: tuple[str, ...] = (),
) -> PreparedAdminUpdate:
    return PreparedAdminUpdate(
        target_values={"MODEL": settings.model},
        settings=settings,
        errors=(),
        pending_fields=pending_fields,
        path=tmp_path / ".env",
        expected=ManagedConfigSnapshot(settings, {}, {}, {}, tmp_path / ".env"),
    )


def messaging_manager() -> ProviderRuntimeManager:
    settings = runtime_settings("nvidia_nim/model").model_copy(
        update={"messaging_platform": "telegram"}
    )
    return ProviderRuntimeManager(settings)


def messaging_application(
    transcriber: TrackingTranscriber | None = None,
) -> ApplicationRuntime:
    return ApplicationRuntime(
        messaging_manager(),
        configuration=AsyncMock(spec=ConfigurationService),
        transcriber=transcriber,
        database=MagicMock(spec_set=SQLiteDatabase),
    )


@asynccontextmanager
async def messaging_startup(
    runtime: ApplicationRuntime,
    messaging: TrackingMessagingRuntime,
    workflow: MagicMock,
    *,
    notice: MessagingStartupNotice | None = None,
) -> AsyncGenerator[MessagingService]:
    """Run the application's actual background startup with local platform and storage doubles."""
    components = MessagingPlatformComponents(
        name="tracking", runtime=messaging, outbound=MagicMock(), startup_notice=notice
    )
    with (
        patch.object(runtime.provider_manager, "start_model_list_refresh"),
        patch.object(runtime.integrations, "start"),
        patch("free_claude_code.runtime.application.remove_retired_chat_history"),
        patch(
            "free_claude_code.runtime.messaging_import.import_legacy", return_value=None
        ),
        patch(
            "free_claude_code.runtime.messaging_sqlite.SQLiteMessagingStore",
            autospec=True,
        ),
        patch(
            "free_claude_code.runtime.messaging_service.messaging_platform_factory.create_messaging_components",
            return_value=components,
        ),
        patch(
            "free_claude_code.messaging.workflow.MessagingWorkflow",
            return_value=workflow,
        ),
        patch.object(
            MessagingService, "start", autospec=True, side_effect=MessagingService.start
        ) as start,
    ):
        await runtime.start()
        runtime.http_started()
        start.assert_called_once()
        service: MessagingService = start.call_args.args[0]
        yield service


async def start_messaging(
    runtime: ApplicationRuntime,
    messaging: TrackingMessagingRuntime,
    workflow: MagicMock,
) -> None:
    with patch("free_claude_code.cli.managed.ManagedClaudeSessionManager"):
        async with messaging_startup(runtime, messaging, workflow) as service:
            await service.wait_background_tasks()
            assert service.snapshot()["state"] == "ready"
    assert messaging.events == ["messaging.start"]
    messaging.events.clear()
