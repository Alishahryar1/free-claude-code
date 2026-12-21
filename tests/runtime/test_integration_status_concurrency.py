import asyncio
import json
import threading
from collections.abc import Awaitable, Callable, Sequence
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from free_claude_code.application.errors import ApplicationUnavailableError
from free_claude_code.application.model_catalog import CatalogModel
from free_claude_code.core.json_types import JsonObject
from free_claude_code.harnesses import claude_integration as claude
from free_claude_code.harnesses import claude_onboarding
from free_claude_code.harnesses import vscode_chat_integration as vscode
from free_claude_code.runtime.application import ApplicationRuntime
from tests.assertions import cancel_pending
from tests.runtime.catalog_support import finish_discovery
from tests.runtime.test_integration_startup import runtime as runtime
from tests.wire_payload import object_payload


@pytest.mark.asyncio
async def test_slow_integration_writer_does_not_block_another(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def held(*_args: object, **_kwargs: object) -> dict[str, bool]:
        _ = loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return {"connected": True}

    monkeypatch.setattr(vscode, "configure", held)
    first = asyncio.create_task(runtime.integrations.connect_vscode_chat())
    try:
        await asyncio.wait_for(entered.wait(), 1)
        result = await asyncio.wait_for(
            runtime.integrations.disconnect_claude_vscode(), 1
        )
        assert result["connected"] is False
        assert not first.done()
    finally:
        release.set()
        await asyncio.gather(first, return_exceptions=True)
        await runtime.close()


@pytest.mark.asyncio
async def test_queued_integration_writer_does_not_block_another(
    runtime: ApplicationRuntime,
) -> None:
    update = runtime.integrations._vscode_update
    first = None
    try:
        async with update.access.read():
            first = asyncio.create_task(runtime.integrations.disconnect_vscode_chat())
            while update.access._waiting_writers == 0:
                await asyncio.sleep(0)
            result = await asyncio.wait_for(
                runtime.integrations.disconnect_claude_vscode(), 1
            )
            assert result["connected"] is False
            assert not first.done()
    finally:
        if first is not None:
            await asyncio.gather(first, return_exceptions=True)
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "other",
    [
        "claude_vscode_status",
        "codex_integration_status",
        "claude_desktop_status",
        "jetbrains_acp_status",
    ],
)
async def test_slow_status_does_not_block_other_integration(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch, other: str
) -> None:
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def held(path: object) -> JsonObject:
        _ = loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return {"connected": False, "paths": {}}

    monkeypatch.setattr(vscode, "status", held)
    task = asyncio.create_task(runtime.integrations.vscode_chat_status())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        status: Callable[[], Awaitable[JsonObject]] = getattr(
            runtime.integrations, other
        )
        result = await asyncio.wait_for(status(), 1)
        assert result["connected"] is False
        assert not task.done()
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await runtime.close()


@pytest.mark.asyncio
async def test_cancelled_reader_drains_before_writer_enters(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, writer_entered, release = (
        asyncio.Event(),
        asyncio.Event(),
        threading.Event(),
    )
    loop = asyncio.get_running_loop()
    status, configure = vscode.status, vscode.configure

    def held(path: Path) -> JsonObject:
        if not entered.is_set():
            _ = loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
        return status(path)

    def record_write(
        path: Path,
        proxy_root_url: str,
        auth_token: str,
        models: Sequence[CatalogModel],
        *,
        only_existing: bool = False,
    ) -> bool:
        _ = loop.call_soon_threadsafe(writer_entered.set)
        return configure(
            path, proxy_root_url, auth_token, models, only_existing=only_existing
        )

    monkeypatch.setattr(vscode, "status", held)
    monkeypatch.setattr(vscode, "configure", record_write)
    reader = asyncio.create_task(runtime.integrations.vscode_chat_status())
    writer = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        cancel_pending(reader)
        await asyncio.sleep(0)
        cancel_pending(reader)
        writer = asyncio.create_task(runtime.integrations.connect_vscode_chat())
        runtime.provider_manager.start_model_list_refresh()
        await finish_discovery(runtime.provider_manager)
        await asyncio.sleep(0)
        assert not reader.done()
        assert not writer_entered.is_set()
        assert (await asyncio.wait_for(runtime.integrations.jetbrains_acp_status(), 1))[
            "connected"
        ] is False
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(reader, 5)
        assert (await asyncio.wait_for(writer, 5))["connected"] is True
        assert writer_entered.is_set()
    finally:
        release.set()
        await asyncio.gather(
            reader, *([writer] if writer is not None else []), return_exceptions=True
        )
        await runtime.close()


@pytest.mark.asyncio
async def test_status_cannot_observe_partial_multifile_write(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    atomic = claude_onboarding.atomic_write_text

    def held(path: Path, content: str) -> None:
        atomic(path, content)
        if path == claude_onboarding.state_path():
            _ = loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)

    monkeypatch.setattr(claude_onboarding, "atomic_write_text", held)
    writer = asyncio.create_task(runtime.integrations.connect_claude_vscode())
    reader = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert claude_onboarding.state_path().exists()
        assert not claude.settings_path().exists()
        reader = asyncio.create_task(runtime.integrations.claude_vscode_status())
        assert (await asyncio.wait_for(runtime.integrations.jetbrains_acp_status(), 1))[
            "connected"
        ] is False
        assert not reader.done()
        release.set()
        assert (await asyncio.wait_for(writer, 5))["connected"] is True
        assert (await asyncio.wait_for(reader, 5))["connected"] is True
    finally:
        release.set()
        await asyncio.gather(
            writer, *([reader] if reader is not None else []), return_exceptions=True
        )
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("first", ["connect", "complete"])
async def test_connect_and_onboarding_share_write_ownership(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch, first: str
) -> None:
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    complete = claude_onboarding.complete
    calls = 0
    path = claude_onboarding.state_path()
    _ = path.write_text('{"theme":"dark"}')

    def held(path: Path) -> JsonObject:
        nonlocal calls
        calls += 1
        if calls == 1:
            _ = loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
        return complete(path)

    monkeypatch.setattr(claude_onboarding, "complete", held)
    operations = [
        runtime.integrations.connect_claude_vscode,
        runtime.integrations.complete_claude_onboarding,
    ]
    if first == "complete":
        operations.reverse()
    writer = asyncio.create_task(operations[0]())
    second = reader = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        second = asyncio.create_task(operations[1]())
        reader = asyncio.create_task(runtime.integrations.claude_onboarding_status())
        assert (await asyncio.wait_for(runtime.integrations.jetbrains_acp_status(), 1))[
            "connected"
        ] is False
        assert not second.done() and not reader.done()
        assert calls == 1
        release.set()
        await asyncio.wait_for(asyncio.gather(writer, second), 5)
        assert (await asyncio.wait_for(reader, 5))["completed"] is True
        assert calls == 2
        assert json.loads(path.read_text()) == {
            "theme": "dark",
            "hasCompletedOnboarding": True,
        }
        assert (await runtime.integrations.claude_vscode_status())["connected"] is True
    finally:
        release.set()
        await asyncio.gather(
            writer,
            *([second] if second is not None else []),
            *([reader] if reader is not None else []),
            return_exceptions=True,
        )
        await runtime.close()


@pytest.mark.asyncio
async def test_cancelled_onboarding_write_is_drained_before_shutdown(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    complete = claude_onboarding.complete

    def held(path: Path) -> JsonObject:
        _ = loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return complete(path)

    monkeypatch.setattr(claude_onboarding, "complete", held)
    writer = asyncio.create_task(runtime.integrations.complete_claude_onboarding())
    close = None
    try:
        await asyncio.wait_for(entered.wait(), 5)
        cancel_pending(writer)
        close = asyncio.create_task(runtime.close())
        await asyncio.sleep(0)
        assert not writer.done() and not close.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(writer, 5)
        assert await asyncio.wait_for(close, 5)
        assert (
            json.loads(claude_onboarding.state_path().read_text())[
                "hasCompletedOnboarding"
            ]
            is True
        )
    finally:
        release.set()
        await asyncio.gather(
            writer, *([close] if close is not None else []), return_exceptions=True
        )
        await runtime.close()


@pytest.mark.asyncio
async def test_continuously_changed_generation_has_bounded_retry(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered, release = asyncio.Queue[str](), threading.Semaphore(0)
    loop = asyncio.get_running_loop()

    def held(
        path: object, url: object, token: str, connected: object = None
    ) -> JsonObject:
        _ = loop.call_soon_threadsafe(entered.put_nowait, token)
        assert release.acquire(timeout=5)
        return {"connected": False, "paths": {}}

    monkeypatch.setattr(claude, "configure", held)
    task = asyncio.create_task(runtime.integrations.claude_vscode_status())
    try:
        for attempt in range(2):
            await asyncio.wait_for(entered.get(), 5)
            await runtime.provider_manager.replace(
                runtime.settings.model_copy(
                    update={"proxy_auth_token": f"rotated-{attempt}"}
                ),
                commit=AsyncMock(),
            )
            release.release()
        with pytest.raises(ApplicationUnavailableError, match="configuration changed"):
            await asyncio.wait_for(task, 5)
        assert entered.empty()
    finally:
        release.release()
        await asyncio.gather(task, return_exceptions=True)
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["restart", "shutdown"])
async def test_availability_is_rechecked_after_status_worker(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()

    def held(path: object) -> JsonObject:
        _ = loop.call_soon_threadsafe(entered.set)
        assert release.wait(5)
        return {"connected": False, "paths": {}}

    monkeypatch.setattr(vscode, "status", held)
    task = asyncio.create_task(runtime.integrations.vscode_chat_status())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        if change == "shutdown":
            await asyncio.wait_for(runtime.close(), 1)
        else:
            runtime._pending_fields = ["PORT"]
        release.set()
        with pytest.raises(ApplicationUnavailableError):
            await asyncio.wait_for(task, 5)
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await runtime.close()


@pytest.mark.asyncio
async def test_startup_finishing_during_skipped_status_repeats_inspection(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    update = runtime.integrations._claude_update
    update.state = "starting"
    loop = asyncio.get_running_loop()
    path = claude.settings_path()
    reads = 0

    def resolve_path() -> Path:
        nonlocal reads
        reads += 1
        if reads == 1:
            _ = loop.call_soon_threadsafe(update.complete)
        return path

    monkeypatch.setattr(claude, "settings_path", resolve_path)

    def replace_configure(*args: object) -> JsonObject:
        return {"connected": True, "paths": {}}

    monkeypatch.setattr(claude, "configure", replace_configure)
    try:
        result = await runtime.integrations.claude_vscode_status()
        assert result["connected"] is True
        assert object_payload(result["update"])["state"] == "ready"
        assert reads == 2
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_same_integration_status_readers_overlap(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch
) -> None:
    both_entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    count = 0
    count_lock = threading.Lock()

    def held(path: object) -> JsonObject:
        nonlocal count
        with count_lock:
            count += 1
            if count == 2:
                _ = loop.call_soon_threadsafe(both_entered.set)
        assert release.wait(5)
        return {"connected": False, "paths": {}}

    monkeypatch.setattr(vscode, "status", held)
    tasks = [
        asyncio.create_task(runtime.integrations.vscode_chat_status()) for _ in range(2)
    ]
    try:
        await asyncio.wait_for(both_entered.wait(), 1)
        assert all(not task.done() for task in tasks)
    finally:
        release.set()
        await asyncio.gather(*tasks, return_exceptions=True)
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("first_failure", [False, True])
async def test_generation_change_discards_old_status_outcome(
    runtime: ApplicationRuntime, monkeypatch: pytest.MonkeyPatch, first_failure: bool
) -> None:
    entered, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    tokens = []
    initial_token = runtime.settings.proxy_auth_token

    def held(
        path: object, url: object, token: str, connected: object = None
    ) -> JsonObject:
        tokens.append(token)
        if len(tokens) == 1:
            _ = loop.call_soon_threadsafe(entered.set)
            assert release.wait(5)
            if first_failure:
                raise ValueError("Old configuration read failed")
        return {"connected": token == "rotated", "paths": {}}

    monkeypatch.setattr(claude, "configure", held)
    task = asyncio.create_task(runtime.integrations.claude_vscode_status())
    try:
        await asyncio.wait_for(entered.wait(), 5)
        await runtime.provider_manager.replace(
            runtime.settings.model_copy(update={"proxy_auth_token": "rotated"}),
            commit=AsyncMock(),
        )
        release.set()
        assert (await asyncio.wait_for(task, 5))["connected"] is True
        assert tokens == [initial_token, "rotated"]
    finally:
        release.set()
        await asyncio.gather(task, return_exceptions=True)
        await runtime.close()
