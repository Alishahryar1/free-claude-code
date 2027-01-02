import asyncio
import errno
import json
import socket
import subprocess
import sys
import threading
from collections.abc import AsyncGenerator, Callable, Iterator
from contextlib import asynccontextmanager
from email.message import Message
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from urllib.error import HTTPError, URLError
from urllib.request import Request

import pytest
import uvicorn
from fastapi import FastAPI

from free_claude_code.cli import commands
from free_claude_code.cli.desktop import DesktopController
from free_claude_code.cli.server_socket import ServerSockets
from free_claude_code.cli.uvicorn_server import RuntimeServer
from free_claude_code.config.paths import managed_env_path
from free_claude_code.config.settings import Settings
from free_claude_code.core.interprocess_lock import InterprocessFileLock
from free_claude_code.core.json_types import JsonObject
from tests.assertions import record_extra


@pytest.fixture
def browser_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[threading.Thread]]:
    workers = []
    start = threading.Thread.start

    def track_start(thread: threading.Thread) -> None:
        if thread.name == "fcc-open-admin-browser":
            workers.append(thread)
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", track_start)
    yield workers
    for worker in workers:
        worker.join(2)
        assert not worker.is_alive()


def test_listeners_remain_exclusive_until_owner_closes() -> None:
    with ServerSockets.reserve("127.0.0.1", 0) as owner:
        address: tuple[str, int] = owner.sockets[0].getsockname()
        port = address[1]
        with pytest.raises(OSError):
            _ = ServerSockets.reserve("127.0.0.1", port)
    with ServerSockets.reserve("127.0.0.1", port) as replacement:
        assert replacement.sockets[0].getsockname()[1] == port


def test_partial_address_failure_closes_every_reserved_socket(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from free_claude_code.cli import server_socket

    listen = MagicMock()
    close_first, close_second = MagicMock(), MagicMock()
    busy = MagicMock(side_effect=OSError(errno.EADDRINUSE, "busy"))
    listeners = [
        MagicMock(spec=socket.socket, listen=listen, close=close_first),
        MagicMock(spec=socket.socket, bind=busy, close=close_second),
    ]
    addresses = [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 12345)),
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 12345, 0, 0)),
    ]

    monkeypatch.setattr(
        server_socket.socket, "getaddrinfo", MagicMock(return_value=addresses)
    )
    monkeypatch.setattr(
        server_socket.socket, "socket", MagicMock(side_effect=listeners)
    )
    with pytest.raises(OSError):
        _ = ServerSockets.reserve("localhost", 12345)
    close_first.assert_called_once()
    close_second.assert_called_once()
    listen.assert_called_once()


@pytest.mark.parametrize("exported", [True, False])
def test_unresolvable_host_names_the_setting_to_fix(
    monkeypatch: pytest.MonkeyPatch, exported: bool
) -> None:
    from free_claude_code.cli import server_socket

    if exported:
        monkeypatch.setenv("HOST", "build-host")
    else:
        monkeypatch.delenv("HOST", raising=False)
    source = "your environment" if exported else managed_env_path()
    lookup = socket.gaierror(-3, "Temporary failure in name resolution")
    monkeypatch.setattr(
        server_socket.socket, "getaddrinfo", MagicMock(side_effect=lookup)
    )
    with pytest.raises(OSError) as raised:
        _ = ServerSockets.reserve("build-host", 8082)
    assert f"HOST is set to 'build-host' in {source}" in str(raised.value)
    assert str(lookup) in str(raised.value)


def test_invalid_port_is_not_blamed_on_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from free_claude_code.cli import server_socket

    lookup = socket.gaierror(socket.EAI_SERVICE, "Servname not supported")
    monkeypatch.setattr(
        server_socket.socket, "getaddrinfo", MagicMock(side_effect=lookup)
    )
    with pytest.raises(OSError) as raised:
        _ = ServerSockets.reserve("127.0.0.1", -1)
    assert raised.value is lookup


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["lifespan", "quit", "normal"])
async def test_uvicorn_readiness_and_early_exit_close_runtime(failure: str) -> None:
    ready, close = MagicMock(), AsyncMock(return_value=True)
    began = asyncio.Event()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
        if failure == "lifespan":
            raise RuntimeError("controlled startup failure")
        if failure == "quit":
            server.should_exit = True
        yield

    app = FastAPI(lifespan=lifespan)
    with ServerSockets.reserve("127.0.0.1", 0) as owner:
        address: tuple[str, int] = owner.sockets[0].getsockname()
        port = address[1]

        def started() -> None:
            ready()
            server.should_exit = True

        server = RuntimeServer(
            uvicorn.Config(app, log_config=None, lifespan="on"),
            begin_shutdown=began.set,
            on_started=started,
            close_runtime=close,
        )
        async with asyncio.timeout(3):
            if failure == "lifespan":
                with pytest.raises(SystemExit) as exited:
                    await server.serve(owner.sockets)
                assert exited.value.code == 3
            else:
                await server.serve(owner.sockets)
        assert began.is_set()
        close.assert_awaited_once()
        assert ready.call_count == (1 if failure == "normal" else 0)
    with ServerSockets.reserve("127.0.0.1", port):
        pass


@pytest.mark.skipif(sys.platform != "win32", reason="Windows socket error codes")
def test_port_held_on_every_interface_is_reported_as_in_use() -> None:
    with ServerSockets.reserve("0.0.0.0", 0) as owner:
        address: tuple[str, int] = owner.sockets[0].getsockname()
        with pytest.raises(OSError) as raised:
            _ = ServerSockets.reserve("127.0.0.1", address[1])
    assert raised.value.errno == errno.EADDRINUSE


def _server_status(settings: Settings, status: str = "running") -> JsonObject:
    return {
        "instance_id": "a" * 32,
        "status": status,
        "host": settings.host,
        "port": settings.port,
        "provider_status": [],
        "cached_models": {},
    }


def _status_request(payload: JsonObject) -> MagicMock:
    body = json.dumps(payload).encode()

    def open_status(request: Request, *, timeout: float) -> BytesIO:
        return BytesIO(body)

    return MagicMock(side_effect=open_status)


@pytest.mark.parametrize("valid", [False, True])
@pytest.mark.parametrize("browser_result", [True, False, RuntimeError("opener failed")])
def test_existing_server_must_identify_itself_as_fcc(
    monkeypatch: pytest.MonkeyPatch,
    browser_workers: object,
    valid: bool,
    browser_result: bool | RuntimeError,
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings()
    payload: JsonObject = _server_status(settings) if valid else {"unrelated": "server"}
    monkeypatch.setattr(commands, "open_local_request", _status_request(payload))
    browser = MagicMock(
        side_effect=browser_result if isinstance(browser_result, Exception) else None,
        return_value=browser_result,
    )
    monkeypatch.setattr(commands.webbrowser, "open", browser)
    assert commands.open_admin_when_ready(settings) is valid
    assert browser.call_count == int(valid)
    if valid and browser_result is not True:
        assert len(caplog.records) == 1
        assert record_extra(caplog.records[0])["instance_id"] == payload["instance_id"]


@pytest.mark.parametrize("automatic", [False, True], ids=["tray", "automatic"])
@pytest.mark.parametrize("raises", [False, True])
def test_browser_warning_retains_owning_instance_after_server_exit(
    monkeypatch: pytest.MonkeyPatch,
    browser_workers: list[threading.Thread],
    caplog: pytest.LogCaptureFixture,
    automatic: bool,
    raises: bool,
) -> None:
    supervisor = commands.ServerSupervisor(console_logging=False)
    settings = Settings()
    entered, release = threading.Event(), threading.Event()
    instances: list[str] = []

    def build(*args: object, **kwargs: object) -> SimpleNamespace:
        instance_id = f"instance-{len(instances)}"
        instances.append(instance_id)
        return SimpleNamespace(
            runtime=SimpleNamespace(
                instance_id=instance_id,
                is_closed=True,
                http_started=lambda: None,
                begin_shutdown=lambda: None,
                close=AsyncMock(return_value=True),
            )
        )

    def browser(url: object) -> bool:
        entered.set()
        assert release.wait(5)
        if raises:
            raise RuntimeError("opener failed")
        return False

    class Server:
        def __init__(
            self, config: object, *, on_started: Callable[[], None], **kwargs: object
        ):
            self.on_started = on_started

        def run(self, **kwargs: object) -> None:
            self.on_started()
            if not automatic:
                tray = threading.Thread(target=supervisor.request_open_admin)
                tray.start()
                tray.join(2)
                assert not tray.is_alive()
            assert entered.wait(2)

    monkeypatch.setattr("free_claude_code.runtime.bootstrap.build_asgi_app", build)

    def replace_Config(*args: object, **kwargs: object) -> None:
        return None

    monkeypatch.setattr(uvicorn, "Config", replace_Config)
    monkeypatch.setattr("free_claude_code.cli.uvicorn_server.RuntimeServer", Server)
    monkeypatch.setattr(commands.webbrowser, "open", browser)
    try:
        for _ in range(2):
            entered.clear()
            _ = supervisor._run_bound(
                settings, [], open_admin_browser=automatic, restart_generation=0
            )
    finally:
        release.set()
        for worker in browser_workers:
            worker.join(2)
    assert len(caplog.records) == 2
    assert {record_extra(record)["instance_id"] for record in caplog.records} == set(
        instances
    )


@pytest.mark.parametrize(
    ("occupant", "expected"),
    [
        ("running", "FCC is already running on port 8082. Use it at http://"),
        ("stopping", "The FCC instance on port 8082 is still stopping."),
        ("other", "port 8082 is already in use by another program"),
        ("not_found", "port 8082 is already in use by another program"),
        ("forbidden", "port 8082 is already in use. If FCC is not already running"),
        ("unreachable", "port 8082 is already in use. If FCC is not already running"),
    ],
)
def test_terminal_serve_explains_busy_port(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    occupant: str,
    expected: str,
) -> None:
    settings = Settings()
    monkeypatch.setattr(commands, "get_settings", lambda: settings)
    monkeypatch.setattr(
        commands.ServerSupervisor,
        "run",
        MagicMock(side_effect=OSError(errno.EADDRINUSE, "Address already in use")),
    )
    if occupant == "unreachable":
        request = MagicMock(side_effect=URLError("refused"))
    elif occupant in {"not_found", "forbidden"}:
        code = 404 if occupant == "not_found" else 403
        error = HTTPError("url", code, "error", Message(), None)
        error.close()  # Only the status code matters; release its body up front.
        request = MagicMock(side_effect=error)
    else:
        payload: JsonObject = (
            _server_status(settings, occupant)
            if occupant != "other"
            else {"unrelated": "server"}
        )
        request = _status_request(payload)
    monkeypatch.setattr(commands, "open_local_request", request)

    with pytest.raises(SystemExit) as exited:
        commands.serve()

    assert exited.value.code == 1
    assert expected in caplog.text
    request.assert_called_once()


def test_terminal_serve_reports_other_startup_errors_unchanged(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        commands.ServerSupervisor,
        "run",
        MagicMock(side_effect=OSError(errno.EACCES, "Permission denied")),
    )
    request = MagicMock()
    monkeypatch.setattr(commands, "open_local_request", request)

    with pytest.raises(SystemExit) as exited:
        commands.serve()

    assert exited.value.code == 1
    assert "Could not start FCC: [Errno" in caplog.text
    request.assert_not_called()


@pytest.mark.parametrize("change", ["none", "stop", "restart", "settings"])
def test_queued_browser_rechecks_owner_before_handoff(
    monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    supervisor = commands.ServerSupervisor()
    settings = Settings()
    assert supervisor.schedule_run()
    supervisor._ready_settings = settings
    supervisor._ready_instance_id = "queued-instance"
    queued = []

    def queue_start(thread: threading.Thread) -> None:
        queued.append(thread)

    monkeypatch.setattr(threading.Thread, "start", queue_start)
    browser = MagicMock(return_value=True)
    monkeypatch.setattr(commands.webbrowser, "open", browser)
    supervisor.request_open_admin()
    if change == "stop":
        supervisor.request_stop()
    elif change == "restart":
        assert supervisor.request_restart()
    elif change == "settings":
        supervisor._ready_settings = settings.model_copy()
    assert len(queued) == 1
    queued[0].run()
    assert browser.call_count == int(change == "none")


@pytest.mark.parametrize("reuse", [False, True])
def test_browser_thread_start_failure_does_not_fail_fcc(
    monkeypatch: pytest.MonkeyPatch, reuse: bool, caplog: pytest.LogCaptureFixture
) -> None:
    settings = Settings()
    browser = MagicMock()
    monkeypatch.setattr(commands.webbrowser, "open", browser)
    monkeypatch.setattr(
        threading.Thread, "start", MagicMock(side_effect=RuntimeError("no thread"))
    )
    if reuse:
        monkeypatch.setattr(
            commands, "open_local_request", _status_request(_server_status(settings))
        )
        assert commands.open_admin_when_ready(settings)
    else:
        supervisor = commands.ServerSupervisor()
        supervisor._ready_settings = settings
        supervisor._ready_instance_id = "a" * 32
        supervisor.request_open_admin()
        supervisor.request_stop()
    browser.assert_not_called()
    assert record_extra(caplog.records[-1])["instance_id"] == "a" * 32


def _run_browser_shutdown_probe(
    mode: str, outcome: str, directory: str, setup_delay: str = "0"
) -> None:
    """Run real FCC lifecycle owners with only OS/browser/server dependencies faked."""
    from free_claude_code.cli import desktop, uvicorn_server
    from free_claude_code.config import paths
    from free_claude_code.runtime import bootstrap

    print("probe: setup", flush=True)
    entered = threading.Event()
    patcher = pytest.MonkeyPatch()
    settings = Settings.model_construct(
        host="127.0.0.1", port=0, open_admin_browser=outcome == "automatic"
    )
    patcher.setattr(commands, "load_server_settings", lambda: settings)
    patcher.setattr(desktop, "load_server_settings", lambda: settings)
    patcher.setattr(desktop, "config_dir_path", lambda: Path(directory))
    patcher.setattr(paths, "config_dir_path", lambda: Path(directory))

    def browser(url: str) -> bool:
        assert url == "http://127.0.0.1:0/admin"
        print("probe: browser entered", flush=True)
        entered.set()
        if outcome in {"automatic", "tray", "quit", "timeout"}:
            _ = (
                threading.Event().wait()
            )  # Intentionally never released in this process.
        if outcome == "error":
            raise RuntimeError("opener failed")
        return outcome != "false"

    patcher.setattr(commands.webbrowser, "open", browser)
    cleaned = []
    patcher.setattr(commands, "kill_all_best_effort", lambda: cleaned.append("managed"))

    if mode in {"server", "desktop"}:
        supervisor = commands.ServerSupervisor(console_logging=False)
        runtime = SimpleNamespace(
            instance_id="browser-probe-instance",
            is_closed=True,
            begin_shutdown=lambda: None,
            http_started=lambda: None,
            close=AsyncMock(return_value=True),
        )

        def replace_build_asgi_app(*a: object, **kw: object) -> SimpleNamespace:
            return SimpleNamespace(runtime=runtime)

        patcher.setattr(
            bootstrap,
            "build_asgi_app",
            replace_build_asgi_app,
        )

        class Server:
            def __init__(
                self, _config, *, on_started: Callable[[], None], **kw: object
            ):
                self.on_started = on_started
                self.started = True
                self.should_exit = False

            def run(self, **kw: object) -> None:
                self.on_started()
                if mode == "server":
                    if outcome == "tray":
                        supervisor.request_open_admin()
                    assert (
                        entered.wait()
                    )  # The parent process owns the finite lifecycle deadline.
                    supervisor.request_stop()
                else:
                    assert supervisor.stop_event.wait()

        patcher.setattr(uvicorn_server, "RuntimeServer", Server)

        class Tray:
            def __init__(self, controller: DesktopController):
                self.controller = controller

            def run(self, setup: Callable[[], None]) -> None:
                setup()
                if outcome == "tray":
                    self.controller.open_admin()
                assert (
                    entered.wait()
                )  # The parent process owns the finite lifecycle deadline.
                self.controller.quit()

            def stop(self) -> None:
                pass

        if mode == "server":
            supervisor.run()
        else:
            desktop.DesktopController(
                supervisor, Tray, supervisor.request_open_admin
            ).run()
        assert cleaned == ["managed"]
        assert supervisor.status is commands.ServerStatus.STOPPED
    else:
        # Keep a real existing listener and (for desktop reuse) its singleton lock.
        from free_claude_code.core.interprocess_lock import InterprocessFileLock

        with ServerSockets.reserve("127.0.0.1", 0) as owner:
            settings = Settings.model_validate(
                settings.model_dump() | {"port": owner.sockets[0].getsockname()[1]}
            )

            def reuse_browser(url: str) -> bool:
                assert url == f"http://127.0.0.1:{settings.port}/admin"
                return browser("http://127.0.0.1:0/admin")

            patcher.setattr(commands.webbrowser, "open", reuse_browser)
            patcher.setattr(
                commands,
                "open_local_request",
                _status_request(_server_status(settings)),
            )

            class Tray:
                def __init__(self, controller: DesktopController):
                    self.controller = controller
                    self.stopped = threading.Event()

                def run(self, setup: Callable[[], None]) -> None:
                    setup()
                    assert (
                        entered.wait()
                    )  # The parent process owns the finite lifecycle deadline.
                    if outcome == "quit":
                        self.controller.quit()
                    assert self.stopped.wait()

                def stop(self) -> None:
                    self.stopped.set()

            lock = InterprocessFileLock(Path(directory) / "desktop.lock")
            original_acquire = InterprocessFileLock.acquire

            def acquire(instance: InterprocessFileLock) -> bool:
                print("probe: acquiring desktop lock", flush=True)
                _ = threading.Event().wait(float(setup_delay))
                return original_acquire(instance)

            patcher.setattr(InterprocessFileLock, "acquire", acquire)
            try:
                if mode == "reuse-desktop":
                    assert lock.acquire()
                desktop.launch_desktop(Tray)
                assert cleaned == []
                with pytest.raises(OSError):
                    _ = ServerSockets.reserve(settings.host, settings.port)
            finally:
                lock.release()
    patcher.undo()
    print("FCC exited while preserving its resource ownership", flush=True)


@pytest.mark.parametrize("mode", ["server", "desktop"])
@pytest.mark.parametrize("outcome", ["automatic", "tray"])
def test_owned_fcc_process_exits_with_stalled_browser(
    tmp_path: Path, mode: str, outcome: str
) -> None:
    _assert_browser_probe_exits(tmp_path, mode, outcome)


@pytest.mark.parametrize("mode", ["reuse-desktop", "reuse-terminal"])
@pytest.mark.parametrize("outcome", ["success", "false", "error", "quit", "timeout"])
def test_reusing_desktop_process_exits_without_owning_browser(
    tmp_path: Path, mode: str, outcome: str
) -> None:
    _assert_browser_probe_exits(tmp_path, mode, outcome)


def test_browser_shutdown_waits_for_slow_healthy_setup(tmp_path: Path) -> None:
    _assert_browser_probe_exits(tmp_path, "reuse-terminal", "quit", setup_delay="2.2")


def _assert_browser_probe_exits(
    tmp_path: Path, mode: str, outcome: str, setup_delay: str = "0"
) -> None:
    script = (
        "import runpy, sys; "
        "runpy.run_path(sys.argv[1])['_run_browser_shutdown_probe'](*sys.argv[2:])"
    )
    # subprocess.run kills and reaps only this disposable child on timeout.
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
            __file__,
            mode,
            outcome,
            str(tmp_path),
            setup_delay,
        ],
        capture_output=True,
        text=True,
        timeout=12,
        check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "FCC exited while preserving its resource ownership" in completed.stdout


def test_external_probe_is_cancelled_before_any_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stop = threading.Event()
    stop.set()
    request = MagicMock()
    monkeypatch.setattr(commands, "open_local_request", request)
    assert not commands.open_admin_when_ready(Settings(), stop_event=stop)
    request.assert_not_called()
