"""Real HTTP and supervisor coverage for runtime-owned Apply restarts."""

import socket
import subprocess
import threading
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Never

import httpx
import pytest

from free_claude_code.api.app import create_app
from free_claude_code.api.ports import ApiServices
from free_claude_code.application.code_sessions import CodeService
from free_claude_code.cli import commands, desktop
from free_claude_code.cli.desktop import DesktopController
from free_claude_code.cli.launchers import common
from free_claude_code.cli.launchers.common import ProxyProbe
from free_claude_code.config import paths
from free_claude_code.config.loader import ManagedConfigSnapshot, ManagedConfigStore
from free_claude_code.config.settings import Settings
from free_claude_code.core.interprocess_lock import InterprocessFileLock
from free_claude_code.core.json_types import JsonObject
from free_claude_code.providers.runtime import ProviderRuntime
from free_claude_code.runtime.application import ApplicationRuntime, RestartCallback
from free_claude_code.runtime.asgi import RuntimeASGIApp
from free_claude_code.runtime.code_sessions_sqlite import SQLiteCodeStore
from free_claude_code.runtime.configuration import ConfigurationService
from free_claude_code.runtime.provider_manager import ProviderRuntimeManager
from free_claude_code.runtime.sqlite_database import SQLiteDatabase
from tests.code_sessions_support import FakeHarness
from tests.web_tools_support import StubWebToolsClient
from tests.wire_payload import object_payload, response_object, string_payload


@pytest.mark.parametrize("owner_kind", ["desktop", "terminal"])
@pytest.mark.parametrize("change_port", [False, True])
def test_harness_waits_through_owner_apply_restart(
    monkeypatch: pytest.MonkeyPatch, change_port: bool, owner_kind: str
) -> None:
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.setenv("FCC_OPEN_BROWSER", "0")
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    with socket.socket() as first, socket.socket() as second:
        first.bind(("127.0.0.1", 0))
        second.bind(("127.0.0.1", 0))
        first_address: tuple[str, int] = first.getsockname()
        second_address: tuple[str, int] = second.getsockname()
        port = first_address[1]
        next_port = second_address[1] if change_port else port
    store = ManagedConfigStore()
    store.initialize()
    store.commit(dict(store.read().managed) | {"PORT": str(port)})
    runtimes = []

    def build(settings: Settings, restart_callback: RestartCallback) -> RuntimeASGIApp:
        manager = ProviderRuntimeManager(
            settings,
            runtime_factory=lambda snapshot, admission_registry, history_cache=None: (
                ProviderRuntime(snapshot, admission_registry, None, {})
            ),
        )
        monkeypatch.setattr(manager, "start_model_list_refresh", lambda: None)

        def replace_start_pass(*args: object, **kwargs: object) -> None:
            return None

        monkeypatch.setattr(manager, "_start_pass", replace_start_pass)
        database = SQLiteDatabase(paths.fcc_database_path(), paths.code_lock_path())
        code = CodeService(SQLiteCodeStore(database), FakeHarness())
        runtime = ApplicationRuntime(
            manager,
            configuration=ConfigurationService(ManagedConfigStore()),
            code_service=code,
            database=database,
            transcriber=None,
            restart_callback=restart_callback,
        )
        runtimes.append(runtime)
        return RuntimeASGIApp(
            create_app(
                ApiServices(
                    requests=manager,
                    admin=runtime,
                    integrations=runtime.integrations,
                    tasks=runtime,
                    web_tools=StubWebToolsClient(),
                    code=code,
                )
            ),
            runtime,
        )

    monkeypatch.setattr("free_claude_code.runtime.bootstrap.build_asgi_app", build)
    monkeypatch.setattr(commands, "kill_all_best_effort", lambda: None)
    monkeypatch.setattr(desktop, "config_dir_path", paths.config_dir_path)
    # Exercise both installed owner paths on every host without native tray code.
    monkeypatch.setattr(
        common,
        "sys",
        SimpleNamespace(platform="win32" if owner_kind == "desktop" else "linux"),
    )
    monkeypatch.setattr(common, "PROXY_PREFLIGHT_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(common, "SERVER_STARTUP_POLL_SECONDS", 0.01)

    def unexpected_spawn(_env: Mapping[str, str]) -> Never:
        pytest.fail("The existing FCC process must own its restart")

    monkeypatch.setattr(common, "_spawn_server", unexpected_spawn)
    restart_entered, release_restart = threading.Event(), threading.Event()
    run_once = commands.ServerSupervisor._run_once

    def gated_run(
        self: commands.ServerSupervisor,
        settings: Settings,
        *,
        open_admin_browser: bool,
        restart_generation: int,
    ) -> bool:
        if len(runtimes) > 0:
            restart_entered.set()
            assert release_restart.wait(10)
        return run_once(
            self,
            settings,
            open_admin_browser=open_admin_browser,
            restart_generation=restart_generation,
        )

    monkeypatch.setattr(commands.ServerSupervisor, "_run_once", gated_run)
    wait_for_server = common._wait_for_server

    def release_when_waiting(
        proxy_root_url: str, process: subprocess.Popen[bytes] | None, *, deadline: float
    ) -> ProxyProbe | str:
        release_restart.set()
        return wait_for_server(proxy_root_url, process, deadline=deadline)

    monkeypatch.setattr(common, "_wait_for_server", release_when_waiting)
    trays = []

    class Tray:
        def __init__(self, controller: DesktopController):
            self.controller = controller
            self.stopped = threading.Event()
            trays.append(self)

        def run(self, setup: Callable[[], None]) -> None:
            setup()
            assert self.stopped.wait(20)

        def stop(self) -> None:
            self.stopped.set()

    errors = []
    supervisor = commands.ServerSupervisor(console_logging=False)

    def serve_terminal() -> None:
        try:
            supervisor.run(open_admin_browser=False)
        except BaseException as exc:
            errors.append(exc)

    owner = (
        threading.Thread(target=desktop.launch_desktop, args=(Tray,))
        if owner_kind == "desktop"
        else threading.Thread(target=serve_terminal)
    )
    owner.start()
    try:
        with httpx.Client(trust_env=False, timeout=1) as client:

            def code_ready(on_port: int) -> None:
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    response = client.get(
                        f"http://127.0.0.1:{on_port}/admin/api/code/bootstrap"
                    )
                    if response.json()["storage"]["state"] == "ready":
                        assert response.json()["available"]
                        return
                    time.sleep(0.01)
                pytest.fail("Code storage did not become ready")

            deadline = time.monotonic() + 10
            while True:
                try:
                    before = client.get(f"http://127.0.0.1:{port}/admin/api/status")
                    if before.status_code == 200:
                        break
                except httpx.TransportError:
                    pass
                assert time.monotonic() < deadline
                time.sleep(0.01)
            code_ready(port)
            response = client.post(
                f"http://127.0.0.1:{port}/admin/api/config/apply",
                json={
                    "values": {"PORT": str(next_port)}
                    if change_port
                    else {"LOG_LEVEL": "WARNING"}
                },
            )
            assert response.status_code == 200
            assert (
                object_payload(response_object(response)["restart"])["automatic"]
                is True
            )
            assert restart_entered.wait(5)
            # While the owner holds the configuration lock, a second supervisor
            # must not start: it records the conflict in startup_error instead
            # of raising (see the detach/TOCTOU fix in ServerSupervisor.run).
            second = commands.ServerSupervisor(console_logging=False)
            second.run(open_admin_browser=False)
            assert isinstance(second.startup_error, OSError)
            assert "already owns" in str(second.startup_error)
            assert (
                common.ensure_proxy_available(f"http://127.0.0.1:{next_port}", env={})
                is None
            )
            after = response_object(
                client.get(f"http://127.0.0.1:{next_port}/admin/api/status")
            )
            assert after["instance_id"] != response_object(before)["instance_id"]
            assert after["port"] == next_port
            assert owner.is_alive()
            code_ready(next_port)
    finally:
        release_restart.set()
        if len(trays) > 0:
            trays[0].controller.quit()
        else:
            supervisor.request_stop()
        owner.join(10)
    assert not owner.is_alive()
    assert errors == []
    released = InterprocessFileLock(paths.server_owner_lock_path())
    assert released.acquire()
    released.release()
    assert len(runtimes) == 2
    assert all(runtime.is_closed for runtime in runtimes)


@pytest.mark.parametrize("stop_during_commit", [False, True])
def test_supervised_http_apply_finishes_and_reconnects(
    monkeypatch: pytest.MonkeyPatch, stop_during_commit: bool
) -> None:
    monkeypatch.setenv("HOST", "127.0.0.1")
    monkeypatch.delenv("PORT", raising=False)
    monkeypatch.delenv("LOG_LEVEL", raising=False)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        address: tuple[str, int] = listener.getsockname()
        port = address[1]
    store = ManagedConfigStore()
    store.initialize()
    store.commit(dict(store.read().managed) | {"PORT": str(port)})
    runtimes = []

    def build(settings: Settings, restart_callback: RestartCallback) -> RuntimeASGIApp:
        manager = ProviderRuntimeManager(
            settings,
            runtime_factory=lambda snapshot, admission_registry, history_cache=None: (
                ProviderRuntime(snapshot, admission_registry, None, {})
            ),
        )
        monkeypatch.setattr(manager, "start_model_list_refresh", lambda: None)

        def replace_start_pass(*args: object, **kwargs: object) -> None:
            return None

        monkeypatch.setattr(manager, "_start_pass", replace_start_pass)
        runtime = ApplicationRuntime(
            manager,
            configuration=ConfigurationService(ManagedConfigStore()),
            transcriber=None,
            restart_callback=restart_callback,
        )
        runtimes.append(runtime)
        return RuntimeASGIApp(
            create_app(
                ApiServices(
                    requests=manager,
                    admin=runtime,
                    integrations=runtime.integrations,
                    tasks=runtime,
                    web_tools=StubWebToolsClient(),
                )
            ),
            runtime,
        )

    monkeypatch.setattr("free_claude_code.runtime.bootstrap.build_asgi_app", build)
    monkeypatch.setattr(commands, "kill_all_best_effort", lambda: None)
    supervisor = commands.ServerSupervisor(console_logging=False)
    errors = []

    def serve() -> None:
        try:
            supervisor.run(open_admin_browser=False)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    entered, release = threading.Event(), threading.Event()
    commit = ManagedConfigStore.commit

    def blocked_commit(
        self: ManagedConfigStore,
        values: Mapping[str, str],
        expected: ManagedConfigSnapshot | None = None,
    ) -> None:
        entered.set()
        assert release.wait(10)
        commit(self, values, expected)

    def wait_status(client: httpx.Client, old_id: str | None = None) -> JsonObject:
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            assert errors == []
            try:
                response = client.get("/admin/api/status")
                if response.status_code == 200:
                    status = response_object(response)
                    if (
                        status["status"] == "running"
                        and status["instance_id"] != old_id
                    ):
                        return status
            except httpx.TransportError:
                pass
            time.sleep(0.02)
        pytest.fail("supervisor did not become ready")

    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=5
        ) as client:
            before = wait_status(client)
            monkeypatch.setattr(ManagedConfigStore, "commit", blocked_commit)
            with ThreadPoolExecutor(max_workers=1) as executor:
                apply = executor.submit(
                    client.post,
                    "/admin/api/config/apply",
                    json={"values": {"LOG_LEVEL": "WARNING"}},
                )
                try:
                    assert entered.wait(5)
                    if stop_during_commit:
                        supervisor.request_stop()
                finally:
                    release.set()
                response = apply.result(timeout=10)
            assert response.status_code == 200
            result = response_object(response)
            assert result["applied"] is True
            assert object_payload(result["restart"])["automatic"] is True
            assert (
                object_payload(result["restart"])["instance_id"]
                == before["instance_id"]
            )
            assert (
                object_payload(result["restart"])["admin_url"]
                == f"http://127.0.0.1:{port}/admin"
            )
            if not stop_during_commit:
                after = wait_status(client, string_payload(before["instance_id"]))
                assert after["pending_fields"] == []
                assert len(runtimes) == 2
                assert runtimes[0].is_closed
    finally:
        release.set()
        supervisor.request_stop()
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert errors == []
    assert all(runtime.is_closed for runtime in runtimes)
    assert len(runtimes) == (1 if stop_during_commit else 2)
