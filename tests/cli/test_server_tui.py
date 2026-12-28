"""Headless, pure-logic tests for the ncurses-based server dashboard.

These tests deliberately do not call :meth:`FCCDashboard.run` (which blocks in
``curses.wrapper`` and requires a real terminal). Instead they exercise the
pure render helpers and the dashboard's key handling / state transitions with
a stub supervisor. A pty-based smoke test lives outside CI.
"""

import curses
import errno
import re
import sys
import threading
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import override

import pytest

import free_claude_code.cli.commands as commands
import free_claude_code.cli.server_tui as server_tui
from free_claude_code.cli.commands import _should_use_terminal_ui
from free_claude_code.cli.server_tui import FCCDashboard
from free_claude_code.core.server_telemetry import (
    BreakdownStatsSnapshot,
    HistoryEntrySnapshot,
)
from free_claude_code.core.tui_themes import BUILTIN_THEMES, load_theme, theme_names


class _ExternalStatusStub:
    """Stand-in for the private ``_ExternalFCCStatus`` named tuple."""

    def __init__(self, instance_id: str, running: bool) -> None:
        self.instance_id = instance_id
        self.running = running


def _no_external_status(*args: object, **kwargs: object) -> None:
    return None


def _null_dashboard(_supervisor: object) -> SimpleNamespace:
    return SimpleNamespace(run=lambda: None)


def _external_status_running(*args: object, **kwargs: object) -> _ExternalStatusStub:
    return _ExternalStatusStub("a" * 32, True)


def _stub_server_supervisor(stub: object) -> object:
    def factory(*args: object, **kwargs: object) -> object:
        return stub

    return factory


class _Supervisor:
    def __init__(self) -> None:
        self.stop_event = Event()
        self.status = "Running"
        self._started = True
        self._draining = False
        self._active_requests = 0
        self._drain_started_at: float | None = None
        self._shutdown_warning_seconds = 30
        self._startup_error: Exception | None = None

    def request_stop(self) -> None:
        self.stop_event.set()

    def start(self) -> bool:
        self._started = True
        self._draining = False
        self._drain_started_at = None
        return True

    def stop(self) -> None:
        self.stop_event.set()
        self._started = False

    def join(self, timeout: float | None = None) -> bool:
        return True

    def restart(self) -> None:
        self._started = True

    @property
    def draining(self) -> bool:
        return self._draining

    @property
    def active_requests(self) -> int:
        return self._active_requests

    @property
    def is_running(self) -> bool:
        return self._started

    @property
    def drain_started_at(self) -> float | None:
        return self._drain_started_at

    @property
    def shutdown_warning_seconds(self) -> int:
        return self._shutdown_warning_seconds

    @property
    def startup_error(self) -> Exception | None:
        return self._startup_error


def test_terminal_ui_requires_a_tty_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FCC_TERMINAL_UI", raising=False)
    monkeypatch.setattr(sys, "stdout", SimpleNamespace(isatty=lambda: True))
    monkeypatch.setattr(sys, "stderr", SimpleNamespace(isatty=lambda: True))

    assert _should_use_terminal_ui()

    monkeypatch.setattr(sys, "stderr", SimpleNamespace(isatty=lambda: False))
    assert not _should_use_terminal_ui()


def test_terminal_ui_can_be_disabled_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FCC_TERMINAL_UI", "false")
    assert not _should_use_terminal_ui()


def test_serve_attaches_to_an_existing_owner_in_a_tty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = SimpleNamespace()
    attached: list[object] = []

    def external_fcc_status_stub(
        *args: object, **kwargs: object
    ) -> _ExternalStatusStub:
        return _ExternalStatusStub("a" * 32, True)

    def run_attached_terminal_ui_stub(current_settings: object) -> None:
        attached.append(current_settings)

    monkeypatch.setattr(commands, "_should_use_terminal_ui", lambda: True)
    monkeypatch.setattr(commands, "get_settings", lambda: settings)
    monkeypatch.setattr(commands, "_server_owner_lock_is_held", lambda: True)
    monkeypatch.setattr(commands, "_external_fcc_status", external_fcc_status_stub)
    monkeypatch.setattr(
        commands, "_run_attached_terminal_ui", run_attached_terminal_ui_stub
    )

    commands.serve()

    assert attached == [settings]


def test_tui_configures_file_logging_before_starting_server_thread(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    events: list[str] = []
    settings = SimpleNamespace(
        log_level="INFO", log_raw_api_payloads=False, host="127.0.0.1", port=8082
    )

    def configure_logging_stub(*args: object, **kwargs: object) -> None:
        events.append("configure")

    def logger_add_stub(*args: object, **kwargs: object) -> None:
        events.append("capture")

    monkeypatch.setattr(commands, "get_settings", lambda: settings)
    monkeypatch.setattr(commands, "server_log_path", lambda: tmp_path / "server.log")
    monkeypatch.delenv("LOG_FILE", raising=False)
    monkeypatch.setattr(commands, "configure_logging", configure_logging_stub)
    monkeypatch.setattr(commands.logger, "add", logger_add_stub)

    class Supervisor:
        def __init__(self, *, console_logging: bool) -> None:
            self.stop_event = Event()
            self.status = "Running"
            self._started = True
            self._draining = False
            self._active_requests = 0
            self._drain_started_at: float | None = None
            self._shutdown_warning_seconds = 30
            self._startup_error: Exception | None = None

        def run(self) -> None:
            pass

        def start(self) -> bool:
            self._started = True
            self._draining = False
            self._drain_started_at = None
            thread = Thread(target=self.run)
            thread.start()
            return True

        def stop(self) -> None:
            self.stop_event.set()

        def join(self, timeout: float | None = None) -> bool:
            return True

        def restart(self) -> None:
            self._started = True

        @property
        def draining(self) -> bool:
            return self._draining

        @property
        def active_requests(self) -> int:
            return self._active_requests

        @property
        def drain_started_at(self) -> float | None:
            return self._drain_started_at

        @property
        def shutdown_warning_seconds(self) -> int:
            return self._shutdown_warning_seconds

        @property
        def startup_error(self) -> Exception | None:
            return self._startup_error

        @property
        def is_running(self) -> bool:
            return self._started

        def begin_request(self) -> None:
            self._active_requests += 1

        def end_request(self) -> None:
            if self._active_requests > 0:
                self._active_requests -= 1

    class Thread:
        def __init__(self, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            events.append("thread-start")

        def is_alive(self) -> bool:
            return False

        def join(self, *, timeout: float) -> None:
            pass

    class Dashboard:
        def __init__(self, _supervisor: object) -> None:
            pass

        def run(self) -> None:
            events.append("dashboard-run")

    monkeypatch.setattr(commands, "ServerSupervisor", Supervisor)
    monkeypatch.setattr(commands.threading, "Thread", Thread)
    monkeypatch.setattr(server_tui, "FCCDashboard", Dashboard)

    commands._run_with_terminal_ui(console_logging=False)

    assert events[:3] == ["configure", "capture", "thread-start"]
    assert events[-1] == "dashboard-run"


# -- startup failure detection -------------------------------------------------


def _log_setup_stubs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> SimpleNamespace:
    settings = SimpleNamespace(
        log_level="INFO",
        log_raw_api_payloads=False,
        host="127.0.0.1",
        port=8082,
    )

    def configure_logging_stub(*args: object, **kwargs: object) -> None:
        pass

    def logger_add_stub(*args: object, **kwargs: object) -> None:
        pass

    monkeypatch.setattr(commands, "get_settings", lambda: settings)
    monkeypatch.setattr(commands, "server_log_path", lambda: tmp_path / "server.log")
    monkeypatch.delenv("LOG_FILE", raising=False)
    monkeypatch.setattr(commands, "configure_logging", configure_logging_stub)
    monkeypatch.setattr(commands.logger, "add", logger_add_stub)
    return settings


class _LateStartupErrorSupervisor(_Supervisor):
    """Supervisor whose startup error appears after a short delay."""

    def __init__(self) -> None:
        super().__init__()
        self.status = "Starting"
        threading.Timer(
            0.05,
            lambda: setattr(
                self,
                "_startup_error",
                OSError(errno.EADDRINUSE, "address already in use"),
            ),
        ).start()


def test_tui_polls_for_late_startup_error_instead_of_one_shot_sleep(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ = _log_setup_stubs(monkeypatch, tmp_path)

    def supervisor_stub(*args: object, **kwargs: object) -> _LateStartupErrorSupervisor:
        return _LateStartupErrorSupervisor()

    monkeypatch.setattr(commands, "ServerSupervisor", supervisor_stub)
    monkeypatch.setattr(server_tui, "FCCDashboard", _null_dashboard)
    monkeypatch.setattr(commands, "_external_fcc_status", _no_external_status)

    run_terminal_ui = commands._run_with_terminal_ui
    with pytest.raises(OSError) as exc_info:
        run_terminal_ui(console_logging=False)

    assert exc_info.value.errno == errno.EADDRINUSE


def test_tui_attaches_to_external_owner_after_startup_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    settings = _log_setup_stubs(monkeypatch, tmp_path)
    attached: list[object] = []

    supervisor = _LateStartupErrorSupervisor()
    monkeypatch.setattr(
        commands, "ServerSupervisor", _stub_server_supervisor(supervisor)
    )

    def run_attached_terminal_ui_stub(current_settings: object) -> None:
        attached.append(current_settings)

    monkeypatch.setattr(
        commands, "_run_attached_terminal_ui", run_attached_terminal_ui_stub
    )
    monkeypatch.setattr(commands, "_external_fcc_status", _external_status_running)
    monkeypatch.setattr(server_tui, "FCCDashboard", _null_dashboard)

    run_terminal_ui = commands._run_with_terminal_ui
    run_terminal_ui(console_logging=False)

    assert attached == [settings]


class _StopSpySupervisor(_Supervisor):
    def __init__(self) -> None:
        super().__init__()
        self.stop_calls = 0
        self.join_timeouts: list[float | None] = []

    @override
    def stop(self) -> None:
        self.stop_calls += 1
        self.stop_event.set()

    @override
    def join(self, timeout: float | None = None) -> bool:
        self.join_timeouts.append(timeout)
        return True


def test_tui_stops_server_when_dashboard_exits_without_stopping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _ = _log_setup_stubs(monkeypatch, tmp_path)

    supervisor = _StopSpySupervisor()
    monkeypatch.setattr(
        commands, "ServerSupervisor", _stub_server_supervisor(supervisor)
    )
    monkeypatch.setattr(server_tui, "FCCDashboard", _null_dashboard)
    monkeypatch.setattr(commands, "_external_fcc_status", _no_external_status)

    run_terminal_ui = commands._run_with_terminal_ui
    run_terminal_ui(console_logging=False)

    assert supervisor.stop_calls == 1
    assert len(supervisor.join_timeouts) == 1
    timeout = supervisor.join_timeouts[0]
    assert timeout is not None and timeout > 0


# -- pure render helpers ------------------------------------------------------


def test_format_stat_values() -> None:
    snapshot = {
        "requests_total": 10,
        "requests_completed": 7,
        "requests_failed": 3,
        "tokens_in": 1000,
        "tokens_out": 2000,
        "output_tok_s": 45.5,
        "streaming_bytes_s": 1200.0,
        "first_frame_ms": 120.5,
        "admission_wait_ms": 5.0,
    }
    assert server_tui.format_stat_values(snapshot) == [
        "10",
        "7",
        "3",
        "1000",
        "2000",
        "45.5",
        "1200.0",
        "120.5",
        "5.0",
    ]


def test_format_stat_values_missing_fields() -> None:
    assert server_tui.format_stat_values({}) == [
        "0",
        "0",
        "0",
        "0",
        "0",
        "0",
        "0",
        "-",
        "-",
    ]


def test_format_status_bar() -> None:
    snapshot = {
        "uptime_s": 42.5,
        "requests_total": 10,
        "requests_completed": 7,
        "requests_failed": 3,
    }
    text = server_tui.format_status_bar(snapshot, "Running", 2, False, 30, None, False)
    assert "status: Running" in text
    assert "uptime: 42s" in text
    assert "requests: 10" in text
    assert "active: 2" in text


def test_format_status_bar_draining() -> None:
    import time

    snapshot = {
        "uptime_s": 1.0,
        "requests_total": 0,
        "requests_completed": 0,
        "requests_failed": 0,
    }
    drain_started_at = time.monotonic()
    text = server_tui.format_status_bar(
        snapshot, "Running", 1, True, 30, drain_started_at, False
    )
    assert "Draining" in text
    assert "wrap up in 30s" in text


def test_format_status_bar_attached() -> None:
    snapshot = {"uptime_s": 5.0}
    text = server_tui.format_status_bar(snapshot, "Attached", 0, False, 30, None, True)
    assert "status: Attached" in text


def test_format_breakdown_rows() -> None:
    breakdown: dict[str, BreakdownStatsSnapshot] = {
        "anthropic/claude-3": {
            "requests": 5,
            "tokens_in": 100,
            "tokens_out": 200,
            "avg_duration_ms": 1.5,
            "avg_first_frame_ms": None,
        },
        "ollama/llama3": {
            "requests": 10,
            "tokens_in": 50,
            "tokens_out": 60,
            "avg_duration_ms": None,
            "avg_first_frame_ms": None,
        },
    }
    rows = server_tui.format_breakdown_rows(breakdown)
    # Sorted by request count descending.
    assert rows[0][0] == "ollama/llama3"
    assert rows[0][1] == "10"
    assert rows[1][0] == "anthropic/claude-3"
    assert rows[1][1] == "5"


def test_format_history_rows() -> None:
    history: list[HistoryEntrySnapshot] = [
        {
            "started_at": 50.0,
            "provider": "ollama",
            "model": "llama",
            "wire_api": "chat",
            "duration_ms": None,
            "tokens_in": 1,
            "tokens_out": 2,
            "first_frame_ms": None,
            "outcome": "error",
        },
        {
            "started_at": 100.0,
            "provider": "anthropic",
            "model": "claude",
            "wire_api": "messages",
            "duration_ms": 10.0,
            "tokens_in": 5,
            "tokens_out": 6,
            "first_frame_ms": 2.0,
            "outcome": "ok",
        },
    ]
    rows = server_tui.format_history_rows(history)
    # Newest first.
    assert rows[0][1] == "anthropic"
    assert rows[0][5] == "5/6"
    assert rows[1][1] == "ollama"
    assert re.fullmatch(r"\d{2}:\d{2}:\d{2}", rows[0][0]) is not None


def test_format_log_lines() -> None:
    records: list[dict[str, object]] = [
        {"level": "INFO", "message": "started"},
        {"level": "WARN", "message": "slow", "trace": {"event": "fallback"}},
        {"message": "no level"},
    ]
    lines = server_tui.format_log_lines(records)
    assert lines == [
        "INFO: started",
        "WARN [fallback]: slow",
        "INFO: no level",
    ]


def test_wrap_up_seconds_remaining() -> None:
    import time

    assert server_tui.wrap_up_seconds_remaining(0, None) is None
    assert server_tui.wrap_up_seconds_remaining(30, None) is None
    started = time.monotonic()
    remaining = server_tui.wrap_up_seconds_remaining(30, started)
    assert remaining is not None and 0 <= remaining <= 30


# -- dashboard state / key handling -------------------------------------------


class _FakeThemeRenderer:
    """Stand-in for ThemeRenderer that does not touch curses."""

    def __init__(self, theme: object) -> None:
        self.theme: object = theme

    def apply(self) -> None:
        return None


def test_dashboard_initial_state() -> None:
    supervisor = _Supervisor()
    app = FCCDashboard(supervisor)
    assert app.show_logs is False
    assert app._scroll_breakdown == 0
    assert app._theme_name == "default"
    assert app._theme_names == theme_names()
    assert app._renderer is None
    assert app._status_error == ""


def test_dashboard_handle_key_quit_stops_supervisor() -> None:
    supervisor = _Supervisor()
    app = FCCDashboard(supervisor)
    assert app._handle_key(ord("q")) is True
    assert supervisor.stop_event.is_set()


def test_dashboard_handle_key_attached_quit_detaches_only() -> None:
    supervisor = _Supervisor()
    app = FCCDashboard(supervisor, attached=True)
    assert app._handle_key(ord("q")) is True
    assert not supervisor.stop_event.is_set()


def test_dashboard_handle_key_ctrl_c_detaches() -> None:
    supervisor = _Supervisor()
    app = FCCDashboard(supervisor)
    assert app._handle_key(3) is True  # Ctrl+C


def test_dashboard_handle_key_toggles_logs() -> None:
    supervisor = _Supervisor()
    app = FCCDashboard(supervisor)
    app._handle_key(ord("l"))
    assert app.show_logs is True
    app._handle_key(ord("t"))
    assert app.show_logs is False


def test_dashboard_handle_key_toggle_server() -> None:
    supervisor = _Supervisor()
    app = FCCDashboard(supervisor)
    assert supervisor.is_running is True
    app._handle_key(ord("s"))
    assert supervisor.is_running is False
    app._handle_key(ord("s"))
    assert supervisor.is_running is True


def test_dashboard_handle_key_restart() -> None:
    supervisor = _Supervisor()
    app = FCCDashboard(supervisor)
    app._handle_key(ord("r"))
    assert supervisor._started is True


def test_dashboard_handle_key_scroll_breakdown() -> None:
    supervisor = _Supervisor()
    app = FCCDashboard(supervisor)
    app._handle_key(curses.KEY_DOWN)
    assert app._scroll_breakdown == 1
    app._handle_key(curses.KEY_UP)
    assert app._scroll_breakdown == 0
    app._handle_key(curses.KEY_NPAGE)
    assert app._scroll_breakdown == 5


def test_dashboard_handle_key_theme_cycle(monkeypatch: pytest.MonkeyPatch) -> None:
    supervisor = _Supervisor()
    app = FCCDashboard(supervisor)
    monkeypatch.setattr(server_tui, "ThemeRenderer", _FakeThemeRenderer)
    before = app._theme_name
    assert app._handle_key(ord("T")) is False
    assert app._theme_name != before
    assert app._theme_name in app._theme_names


def test_dashboard_handle_key_unknown_does_nothing() -> None:
    supervisor = _Supervisor()
    app = FCCDashboard(supervisor)
    assert app._handle_key(ord("?")) is False
    assert app.show_logs is False


# -- theme engine -------------------------------------------------------------


def test_theme_names_include_builtins() -> None:
    names = theme_names()
    for builtin in BUILTIN_THEMES:
        assert builtin in names


def test_load_theme_returns_every_role() -> None:
    theme = load_theme("dark")
    assert theme.name == "dark"
    assert set(theme.styles) == {
        "title",
        "status_bar",
        "stat_box",
        "stat_label",
        "stat_value",
        "table_header",
        "table_row",
        "table_row_alt",
        "logs",
        "log_info",
        "log_warn",
        "log_error",
        "border",
        "help",
    }


def test_load_theme_falls_back_to_default() -> None:
    assert load_theme("does-not-exist").name == "default"
