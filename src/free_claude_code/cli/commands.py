"""Implementations for installed Free Claude Code commands."""

import errno
import os
import socket
import sys
import threading
import time
import webbrowser
from collections.abc import Callable
from contextlib import suppress
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, cast
from urllib.error import HTTPError, URLError
from urllib.request import Request

from loguru import logger

from free_claude_code.cli.local_http import open_local_request
from free_claude_code.cli.process_registry import kill_all_best_effort
from free_claude_code.config.loader import (
    ManagedConfigStore,
    clear_settings_cache,
    get_settings,
)
from free_claude_code.config.logging_config import configure_logging
from free_claude_code.config.paths import (
    managed_env_path,
    server_log_path,
    server_owner_lock_path,
)
from free_claude_code.config.server_urls import local_admin_url, local_proxy_root_url
from free_claude_code.config.settings import Settings
from free_claude_code.core.interprocess_lock import InterprocessFileLock
from free_claude_code.core.json_types import load_json_value
from free_claude_code.core.server_telemetry import Snapshot

from .server_socket import ServerSockets

if TYPE_CHECKING:
    import uvicorn

SERVER_GRACEFUL_SHUTDOWN_SECONDS = 30
_BROWSER_HANDOFF_SECONDS = 5.0
_STARTUP_POLL_DEADLINE_SECONDS = 0.5


def _graceful_shutdown_seconds() -> int:
    """Return the graceful shutdown timeout, honoring ``FCC_GRACEFUL_SHUTDOWN_SECONDS``."""
    try:
        return max(
            1,
            int(
                os.environ.get(
                    "FCC_GRACEFUL_SHUTDOWN_SECONDS", SERVER_GRACEFUL_SHUTDOWN_SECONDS
                )
            ),
        )
    except TypeError, ValueError:
        return SERVER_GRACEFUL_SHUTDOWN_SECONDS


def _shutdown_warning_seconds() -> int:
    """Return the shutdown warning duration, honoring ``FCC_SHUTDOWN_WARNING_SECONDS``."""
    try:
        return max(0, int(os.environ.get("FCC_SHUTDOWN_WARNING_SECONDS", 30)))
    except TypeError, ValueError:
        return 30


def _start_admin_browser(
    settings: Settings, eligible: Callable[[], bool], *, instance_id: str
) -> threading.Event:
    """Hand off an optional browser action without keeping FCC alive."""
    completed = threading.Event()
    url = local_admin_url(settings)
    browser_logger = logger.bind(instance_id=instance_id)

    def open_browser() -> None:
        try:
            if eligible() and not webbrowser.open(url):
                browser_logger.warning(
                    "Could not open Admin in a browser. Open {} manually.", url
                )
        except Exception as exc:
            browser_logger.warning(
                "Could not open Admin: {}. Open {} manually.", exc, url
            )
        finally:
            completed.set()

    try:
        threading.Thread(
            target=open_browser, name="fcc-open-admin-browser", daemon=True
        ).start()
    except Exception as exc:
        browser_logger.warning(
            "Could not start the Admin browser: {}. Open {} manually.", exc, url
        )
        completed.set()
    return completed


def serve(*, console_logging: bool = True) -> None:
    """Start and supervise the FastAPI server.

    When attached to a TTY (and not overridden by ``FCC_TERMINAL_UI=0``), the
    server runs on a background thread and a colourful Textual health dashboard
    runs on the main thread. Otherwise behaviour is unchanged: plain log output
    and blocking supervision.
    """
    try:
        if _should_use_terminal_ui():
            settings = get_settings()
            if _server_owner_lock_is_held():
                status = _external_fcc_status(settings, timeout=1.5)
                if status is None or not status.running:
                    raise OSError(
                        errno.EADDRINUSE,
                        "An FCC server owns the lock but cannot be attached to.",
                    )
                _run_attached_terminal_ui(settings)
                return
            _run_with_terminal_ui(console_logging=False)
            return
        ServerSupervisor(console_logging=console_logging).run()
    except OSError as exc:
        if exc.errno == errno.EADDRINUSE:
            _log_port_in_use(get_settings())
        else:
            logger.error("Could not start FCC: {}", exc)
        raise SystemExit(1) from None


def _should_use_terminal_ui() -> bool:
    """Decide whether to launch the Textual dashboard instead of plain logs."""
    forced = os.environ.get("FCC_TERMINAL_UI")
    if forced is not None:
        return forced not in {"0", "false", "no", "off", ""}
    return sys.stdout.isatty() and sys.stderr.isatty()


def _server_owner_lock_is_held() -> bool:
    owner_lock = InterprocessFileLock(server_owner_lock_path())
    if not owner_lock.acquire():
        return True
    owner_lock.release()
    return False


def _run_with_terminal_ui(*, console_logging: bool) -> None:
    """Run the server on a background thread and the TUI on the main thread."""

    from free_claude_code.cli.server_tui import FCCDashboard

    # Capture recent log records for the logs pane without disturbing the file
    # sink already installed by the logging configuration.
    from free_claude_code.core.log_capture import log_capture

    settings = get_settings()
    configure_logging(
        Path(os.getenv("LOG_FILE", server_log_path())),
        level=settings.log_level,
        verbose_third_party=settings.log_raw_api_payloads,
    )
    _ = logger.add(log_capture, level="INFO")
    supervisor = ServerSupervisor(console_logging=console_logging)
    _ = supervisor.start()

    # Poll briefly for startup failures raised on the supervisor's background
    # thread (owner-lock conflicts, port-bind failures). A single short sleep
    # is racy: a conflict that lands just after it expires would otherwise
    # launch a dashboard reporting "Running" while the server is already dead.
    deadline = time.monotonic() + _STARTUP_POLL_DEADLINE_SECONDS
    while time.monotonic() < deadline:
        if supervisor.startup_error is not None:
            break
        if supervisor.status in (ServerStatus.RUNNING, ServerStatus.STOPPED):
            break
        _ = supervisor.stop_event.wait(0.05)

    if supervisor.startup_error is not None:
        status = _external_fcc_status(settings, timeout=1.5)
        if status is not None and status.running:
            _run_attached_terminal_ui(settings)
            return
        raise supervisor.startup_error
    if supervisor.status == ServerStatus.STOPPED:
        raise RuntimeError(
            "FCC server exited during startup; see the server log for details."
        )

    try:
        app = FCCDashboard(supervisor)
        _ = app.run()
    except KeyboardInterrupt:
        # Defensive: FCCDashboard.run swallows Ctrl+C internally, but if it
        # ever propagates, the detach path below handles it.
        pass

    # If the dashboard exited without stopping the server (Ctrl+C detach),
    # stop it now so this process can return the terminal. The server runs in
    # this process and cannot truly outlive the dashboard, so stopping it is
    # the honest behaviour; a detached server can be started directly.
    if not supervisor.stop_event.is_set() and supervisor.is_running:
        supervisor.stop()

    # Graceful shutdown wait (covers both the ``q`` and Ctrl+C paths).
    _ = supervisor.join(timeout=_graceful_shutdown_seconds())


def _run_attached_terminal_ui(settings: Settings) -> None:
    """Show a read-only dashboard for a server owned by another process."""
    from free_claude_code.cli.server_tui import FCCDashboard

    app = FCCDashboard(
        ServerSupervisor(console_logging=False),
        attached=True,
        snapshot_provider=lambda: _external_server_snapshot(settings),
    )
    with suppress(KeyboardInterrupt):
        _ = app.run()


def _external_server_snapshot(settings: Settings) -> Snapshot:
    """Fetch telemetry from the loopback-protected admin API."""
    url = f"{local_proxy_root_url(settings)}/admin/api/server-telemetry"
    with open_local_request(
        Request(url, headers={"Cache-Control": "no-store"}), timeout=1.5
    ) as response:
        payload = load_json_value(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("FCC telemetry response must be an object.")
    snapshot = payload.get("snapshot")
    if not isinstance(snapshot, dict):
        raise ValueError("FCC telemetry response has no snapshot.")
    return cast(Snapshot, snapshot)


def _log_port_in_use(settings: Settings) -> None:
    """Explain a busy port, telling a running FCC apart from another program."""
    status = None
    try:
        status = _external_fcc_status(settings, timeout=1.5)
        other_program = status is None
    except HTTPError as exc:
        # Admin rejects non-loopback requests, so a 403 cannot rule out FCC.
        other_program = exc.code != 403
    except ValueError:
        other_program = True
    except OSError:
        other_program = False
    if status is not None and status.running:
        logger.error(
            "FCC is already running on port {}. Use it at {}, or stop it before "
            "starting another instance.",
            settings.port,
            local_admin_url(settings),
        )
    elif status is not None:
        logger.error(
            "The FCC instance on port {} is still stopping. Try again in a moment.",
            settings.port,
        )
    elif other_program:
        logger.error(
            "Could not start FCC: port {} is already in use by another program. "
            "Stop that program, or set PORT to a free port in {}.",
            settings.port,
            managed_env_path(),
        )
    else:
        logger.error(
            "Could not start FCC: port {} is already in use. If FCC is not already "
            "running, stop the program using it, or set PORT to a free port in {}.",
            settings.port,
            managed_env_path(),
        )


class ServerStatus(StrEnum):
    """Observable state of the server owned by a supervisor."""

    STARTING = "Starting"
    RUNNING = "Running"
    DRAINING = "Draining"
    STOPPING = "Stopping"
    STOPPED = "Stopped"


class ServerSupervisor:
    """Own one FCC server lifecycle, including config-driven restarts."""

    def __init__(self, *, console_logging: bool = True) -> None:
        self._console_logging = console_logging
        self._lock = threading.Lock()
        self._server: uvicorn.Server | None = None
        self._run_scheduled = False
        self._running = False
        self._draining = False
        self.stop_event = threading.Event()
        self._ready_settings: Settings | None = None
        self._ready_instance_id: str | None = None
        self._pending_admin = False
        self._auto_browser_opened = False
        self._owned_server = False
        self._restart_generation = 0
        self._server_thread: threading.Thread | None = None
        self._active_requests = 0
        self._drain_started_at: float | None = None
        self._startup_error: Exception | None = None

    @property
    def status(self) -> ServerStatus:
        with self._lock:
            if self._run_scheduled:
                return ServerStatus.STARTING
            if not self._running:
                return ServerStatus.STOPPED
            if self._draining:
                return ServerStatus.DRAINING
            if self._server is None:
                return ServerStatus.STARTING
            if self._server.should_exit:
                return ServerStatus.STOPPING
            if self._server.started:
                return ServerStatus.RUNNING
            return ServerStatus.STARTING

    @property
    def draining(self) -> bool:
        """Return True while the server is draining in-flight requests."""
        with self._lock:
            return self._draining

    @property
    def active_requests(self) -> int:
        """Return the number of in-flight requests being drained."""
        with self._lock:
            return self._active_requests

    @property
    def drain_started_at(self) -> float | None:
        """Return the monotonic timestamp when draining began, or None."""
        with self._lock:
            return self._drain_started_at

    @property
    def shutdown_warning_seconds(self) -> int:
        """Return the configured shutdown warning duration in seconds."""
        return _shutdown_warning_seconds()

    def begin_request(self) -> None:
        """Mark one request as in-flight (for graceful drain tracking)."""
        with self._lock:
            self._active_requests += 1

    def end_request(self) -> None:
        """Mark one in-flight request as complete."""
        with self._lock:
            if self._active_requests > 0:
                self._active_requests -= 1

    def schedule_run(self) -> bool:
        """Reserve a worker run before its thread starts."""

        with self._lock:
            if self.stop_event.is_set() or self._run_scheduled or self._running:
                return False
            self._run_scheduled = True
            return True

    def run(
        self,
        *,
        open_admin_browser: bool | None = None,
        existing_server: Callable[[Settings], bool] | None = None,
    ) -> None:
        """Block until stopped, applying only fully closed Admin restarts."""

        with self._lock:
            self._run_scheduled = False
            if self._running:
                raise RuntimeError("The FCC server supervisor is already running.")
            if self.stop_event.is_set():
                return
            self._running = True
            self._owned_server = False

        self._auto_browser_opened = False
        owner_lock = InterprocessFileLock(server_owner_lock_path())
        try:
            try:
                if not owner_lock.acquire():
                    if existing_server is not None and existing_server(
                        load_server_settings()
                    ):
                        return
                    # Store the error instead of raising: the caller may want to
                    # attach to the existing server rather than crash.
                    self._startup_error = OSError(
                        errno.EADDRINUSE,
                        "Another FCC server already owns this configuration.",
                    )
                    return
                while not self._is_stop_requested():
                    with self._lock:
                        restart_generation = self._restart_generation
                    settings = load_server_settings()
                    should_open_admin = (
                        settings.open_admin_browser
                        if open_admin_browser is None
                        else open_admin_browser
                    ) and not self._auto_browser_opened
                    try:
                        restart = self._run_once(
                            settings,
                            open_admin_browser=should_open_admin,
                            restart_generation=restart_generation,
                        )
                    except OSError as exc:
                        if (
                            exc.errno == errno.EADDRINUSE
                            and existing_server is not None
                            and existing_server(settings)
                        ):
                            return
                        raise
                    if not restart:
                        return
                    clear_settings_cache()
            except KeyboardInterrupt:
                return
        finally:
            try:
                with self._lock:
                    self._server = None
                    self._running = False
                if self._owned_server:
                    kill_all_best_effort()
            finally:
                owner_lock.release()

    def request_restart(self) -> bool:
        """Reload an active generation or coalesce into a scheduled fresh run."""

        with self._lock:
            if self.stop_event.is_set():
                return False
            if self._run_scheduled:
                self._restart_generation += 1
                return True
            if not self._running:
                return False
            self._restart_generation += 1
            if self._server is not None:
                self._server.should_exit = True
            return True

    def request_stop(self) -> None:
        """Permanently stop this supervisor after graceful runtime cleanup.

        Enters a draining state so in-flight requests can complete before the
        server fully stops, avoiding hard API errors on active sessions.
        """

        with self._lock:
            self._draining = True
            self._drain_started_at = time.monotonic()
            self.stop_event.set()
            self._run_scheduled = False
            if self._server is not None:
                self._server.should_exit = True

    @property
    def is_running(self) -> bool:
        """Return True while the server loop is running (including starting/stopping)."""
        with self._lock:
            return self._running

    @property
    def startup_error(self) -> Exception | None:
        """Return an exception raised while starting the server, if any."""
        with self._lock:
            return self._startup_error

    def start(self) -> bool:
        """Start the server loop on a background thread if not already running.

        Clears any prior stop request so the server can be started again after
        it has been stopped. Returns False if the server is already running or
        a start is already scheduled.
        """
        with self._lock:
            if self._running or self._run_scheduled:
                return False
            self.stop_event.clear()
            self._draining = False
            self._drain_started_at = None
        self._server_thread = threading.Thread(
            target=self.run, name="fcc-server", daemon=False
        )
        self._server_thread.start()
        return True

    def stop(self) -> None:
        """Request a graceful server stop (same as :meth:`request_stop`)."""
        self.request_stop()

    def restart(self) -> None:
        """Request a server restart.

        Enters a draining state so in-flight requests complete before the
        server reloads settings and reinitializes the provider runtime on the
        next loop iteration, picking up any new installation or config.
        """

        with self._lock:
            self._draining = True
            self._drain_started_at = time.monotonic()
        _ = self.request_restart()

    def join(self, timeout: float | None = None) -> bool:
        """Wait for the server thread to finish.

        Returns True if the thread finished within the timeout, False otherwise.
        """
        thread = self._server_thread
        if thread is None:
            return True
        thread.join(timeout=timeout)
        return not thread.is_alive()

    def _is_stop_requested(self) -> bool:
        with self._lock:
            return self.stop_event.is_set()

    def request_open_admin(self) -> None:
        with self._lock:
            if self.stop_event.is_set():
                return
            self._pending_admin = True
            settings = self._ready_settings
            instance_id = self._ready_instance_id
            generation = self._restart_generation
        if settings is not None and instance_id is not None:
            self._open_admin(settings, generation, instance_id)

    def _open_admin(
        self, settings: Settings, generation: int, instance_id: str
    ) -> None:
        def eligible() -> bool:
            with self._lock:
                if (
                    self.stop_event.is_set()
                    or self._restart_generation != generation
                    or self._ready_settings is not settings
                ):
                    return False
                self._pending_admin = False
                return True

        _ = _start_admin_browser(settings, eligible, instance_id=instance_id)

    def _run_once(
        self,
        settings: Settings,
        *,
        open_admin_browser: bool,
        restart_generation: int,
    ) -> bool:
        with ServerSockets.reserve(settings.host, settings.port) as listeners:
            self._owned_server = True
            if self.stop_event.is_set():
                return False
            # A fresh server instance is starting: clear the draining flag so
            # the TUI status reflects that the server is accepting requests again.
            with self._lock:
                self._draining = False
                self._drain_started_at = None
            return self._run_bound(
                settings,
                listeners.sockets,
                open_admin_browser=open_admin_browser,
                restart_generation=restart_generation,
            )

    def _run_bound(
        self,
        settings: Settings,
        sockets: list[socket.socket],
        *,
        open_admin_browser: bool,
        restart_generation: int,
    ) -> bool:
        import uvicorn

        from free_claude_code.runtime.bootstrap import build_asgi_app

        from .uvicorn_server import RuntimeServer, uvicorn_log_config

        asgi_app = build_asgi_app(
            settings,
            restart_callback=self._request_runtime_restart,
        )
        config = uvicorn.Config(
            asgi_app,
            host=settings.host,
            port=settings.port,
            log_level="debug",
            log_config=uvicorn_log_config(console=self._console_logging),
            timeout_graceful_shutdown=_graceful_shutdown_seconds(),
        )

        def on_started() -> None:
            with self._lock:
                if (
                    self._server is not server
                    or self.stop_event.is_set()
                    or self._restart_generation != restart_generation
                ):
                    return
                self._ready_settings = settings
                self._ready_instance_id = asgi_app.runtime.instance_id
                should_open = open_admin_browser or self._pending_admin
                if open_admin_browser:
                    self._auto_browser_opened = True
            asgi_app.runtime.http_started()
            if should_open:
                self._open_admin(
                    settings, restart_generation, asgi_app.runtime.instance_id
                )

        server = RuntimeServer(
            config,
            begin_shutdown=asgi_app.runtime.begin_shutdown,
            on_started=on_started,
            close_runtime=asgi_app.runtime.close,
        )
        with self._lock:
            self._server = server
            if (
                self.stop_event.is_set()
                or self._restart_generation != restart_generation
            ):
                server.should_exit = True

        try:
            with logger.contextualize(instance_id=asgi_app.runtime.instance_id):
                server.run(sockets=sockets)
        finally:
            with self._lock:
                if self._server is server:
                    self._server = None
                    self._ready_settings = None
                    self._ready_instance_id = None

        with self._lock:
            restart_requested = self._restart_generation != restart_generation
            stop_requested = self.stop_event.is_set()
        return restart_requested and not stop_requested and asgi_app.runtime.is_closed

    def _request_runtime_restart(self) -> None:
        _ = self.request_restart()


def load_server_settings() -> Settings:
    """Return canonical settings after repairing invalid managed proxies."""

    settings = get_settings()
    removed = ManagedConfigStore().repair_invalid_provider_proxies()
    if len(removed) == 0:
        return settings

    logger.warning(
        "Removed invalid managed provider proxy settings from {}: {}. "
        "Configure valid proxy URLs in Admin if needed.",
        managed_env_path(),
        ", ".join(removed),
    )
    clear_settings_cache()
    return get_settings()


class _ExternalFCCStatus(NamedTuple):
    instance_id: str
    running: bool


def _external_fcc_status(
    settings: Settings, *, timeout: float
) -> _ExternalFCCStatus | None:
    """Identify the FCC instance on this port and whether it is running."""
    url = f"{local_proxy_root_url(settings)}/admin/api/status"
    with open_local_request(Request(url), timeout=timeout) as response:
        payload = load_json_value(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        return None
    instance_id = payload.get("instance_id")
    state = payload.get("status")
    if not (
        isinstance(instance_id, str)
        and len(instance_id) == 32
        and state in ("running", "stopping")
        and isinstance(payload.get("host"), str)
        and payload.get("port") == settings.port
        and isinstance(payload.get("provider_status"), list)
        and isinstance(payload.get("cached_models"), dict)
    ):
        return None
    return _ExternalFCCStatus(instance_id, running=state == "running")


def open_admin_when_ready(
    settings: Settings, *, stop_event: threading.Event | None = None
) -> bool:
    """Recognize an external FCC instance and attempt to open its local Admin page."""
    stop = stop_event if stop_event is not None else threading.Event()
    deadline = time.monotonic() + 30.0
    while not stop.is_set() and time.monotonic() < deadline:
        try:
            status = _external_fcc_status(settings, timeout=1.5)
            if status is None:
                return False
            if status.running and not stop.is_set():
                completed = _start_admin_browser(
                    settings,
                    lambda: not stop.is_set(),
                    instance_id=status.instance_id,
                )
                # This extra launcher is about to exit: allow a brief URL handoff.
                handoff_deadline = time.monotonic() + _BROWSER_HANDOFF_SECONDS
                while not stop.is_set():
                    remaining = handoff_deadline - time.monotonic()
                    if remaining <= 0 or completed.wait(min(0.05, remaining)):
                        break
                return True
        except HTTPError, ValueError:
            return False
        except URLError, OSError:
            pass
        _ = stop.wait(0.15)
    return False
