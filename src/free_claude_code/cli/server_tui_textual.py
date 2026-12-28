"""Textual health dashboard for the ``fcc-server`` terminal UI.

Runs on the main thread while the uvicorn server runs on a background thread.
Reads in-memory telemetry (:mod:`free_claude_code.core.server_telemetry`) and
recent log records (:mod:`free_claude_code.core.log_capture`) every refresh and
renders a colourful analytics view plus a toggleable logs view.

Key bindings:
    ``q``           Stop the server gracefully and exit the process.
    ``Ctrl+C``      Detach the dashboard; the server keeps serving in the
                    background and a hint line shows how to stop it.
    ``l`` / ``t``   Toggle between the analytics and logs panes.
"""

import time
from collections.abc import Callable
from threading import Event
from typing import ClassVar, Protocol, cast, override

from textual.app import App, ComposeResult
from textual.binding import Binding, BindingType
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.timer import Timer
from textual.widgets import DataTable, Footer, Header, Static

from free_claude_code.core.log_capture import log_capture
from free_claude_code.core.server_telemetry import (
    BreakdownStatsSnapshot,
    HistoryEntrySnapshot,
    Snapshot,
    telemetry,
)

REFRESH_SECONDS = 1.0
LOG_LINES = 60

BREAKDOWN_COLUMNS = (
    "Provider / model",
    "Requests",
    "Tok in",
    "Tok out",
    "Avg dur (ms)",
    "TTFT (ms)",
)
HISTORY_COLUMNS = (
    "Time",
    "Provider",
    "Model",
    "API",
    "Dur (ms)",
    "Tok in/out",
    "TTFT (ms)",
    "Outcome",
)

STAT_LABELS = (
    "requests",
    "ok",
    "errors",
    "tokens in",
    "tokens out",
    "tok/s out",
    "bytes/s",
    "TTFT (ms)",
    "adm wait (ms)",
)


class _SupervisorLike(Protocol):
    """Subset of :class:`free_claude_code.cli.commands.ServerSupervisor` used by the TUI.

    Defined here (rather than imported) so ``cli.server_tui`` does not import
    ``cli.commands`` and form an import cycle.
    """

    def request_stop(self) -> None: ...

    def start(self) -> bool: ...

    def stop(self) -> None: ...

    def join(self, timeout: float | None = None) -> bool: ...

    def restart(self) -> None: ...

    @property
    def stop_event(self) -> Event: ...

    @property
    def is_running(self) -> bool: ...

    @property
    def draining(self) -> bool: ...

    @property
    def active_requests(self) -> int: ...

    @property
    def drain_started_at(self) -> float | None: ...

    @property
    def shutdown_warning_seconds(self) -> int: ...

    @property
    def status(self) -> object: ...


class TextualFCCDashboard(App[object]):
    """Colourful health dashboard for the FCC server."""

    CSS = """
    Screen {
        layout: vertical;
    }

    #title {
        width: 100%;
        height: 3;
        content-align: center middle;
        text-style: bold italic;
        color: $text;
        background: $primary;
        padding: 0 1;
    }

    #status-bar {
        height: 1;
        width: 100%;
        color: $text-muted;
        padding: 0 1;
    }

    #stats {
        height: 6;
        width: 100%;
        layout: horizontal;
    }

    .stat-box {
        width: 1fr;
        height: 1fr;
        padding: 0 1;
        background: $surface;
        margin: 0 1;
    }

    .stat-label {
        color: $text-muted;
        text-style: italic;
    }

    .stat-value {
        text-style: bold;
        width: 1fr;
    }

    #tabs {
        height: 1fr;
        width: 100%;
    }

    #analytics-pane {
        height: 1fr;
        width: 1fr;
    }

    #logs-pane {
        height: 1fr;
        width: 1fr;
        display: none;
    }

    #logs-text {
        width: 1fr;
        height: 1fr;
        padding: 0 1;
    }

    Footer {
        background: $primary;
        color: $text;
    }
    """

    BINDINGS: ClassVar[list[BindingType]] = [
        Binding("q", "quit_server", "Stop server & exit", priority=True),
        Binding("ctrl+c", "detach", "Detach (server keeps running)", priority=True),
        Binding("s", "toggle_server", "Toggle server stop/start", priority=True),
        Binding("r", "restart_server", "Restart server (drain/wait)", priority=True),
        Binding("l", "toggle_pane", "Toggle logs", priority=True),
        Binding("t", "toggle_pane", "Toggle logs", show=False, priority=True),
    ]

    show_logs: bool = False

    _stat_values: list[Static]
    _breakdown_table: DataTable[object]
    _history_table: DataTable[object]
    _timer: Timer | None

    def __init__(
        self,
        supervisor: _SupervisorLike,
        *,
        attached: bool = False,
        snapshot_provider: Callable[[], Snapshot] | None = None,
    ) -> None:
        super().__init__()
        self._supervisor = supervisor
        self._attached = attached
        self._snapshot_provider = (
            snapshot_provider if snapshot_provider is not None else telemetry.snapshot
        )
        self._stat_values = []
        self._breakdown_table = DataTable[object](id="breakdown-table")
        self._history_table = DataTable[object](id="history-table")
        self._timer = None

    # -- composition -------------------------------------------------------

    @override
    def compose(self) -> ComposeResult:
        yield Header(name="FCC Server", show_clock=True)
        yield Static(id="title")
        yield Static(id="status-bar")
        with Horizontal(id="stats"):
            for index in range(len(STAT_LABELS)):
                with Vertical(classes="stat-box"):
                    yield Static(classes="stat-label")
                    value = Static(classes="stat-value", id=f"stat-value-{index}")
                    self._stat_values.append(value)
                    yield value
        if self._attached:
            yield Static(
                "q / Ctrl+C Detach · l Toggle logs · server keeps running",
                id="attached-help",
            )
        else:
            yield Footer()
        yield Vertical(
            Static("Provider / model breakdown", classes="stat-label"),
            self._breakdown_table,
            Static(""),
            Static("Recent request history", classes="stat-label"),
            self._history_table,
            id="tabs",
        )
        yield ScrollableContainer(Static(id="logs-text"), id="logs-pane")

    def on_mount(self) -> None:
        title = self.query_one("#title", Static)
        assert isinstance(title, Static)
        title.update(
            "Free Claude Code · Server Health Dashboard"
            + (" · Attached" if self._attached else "")
        )
        for column in BREAKDOWN_COLUMNS:
            _ = self._breakdown_table.add_column(column)
        for column in HISTORY_COLUMNS:
            _ = self._history_table.add_column(column)
        self._timer = self.set_interval(REFRESH_SECONDS, self._refresh)
        self._refresh()
        self._apply_pane_visibility()

    # -- pane visibility ---------------------------------------------------

    def _apply_pane_visibility(self) -> None:
        analytics = self.query_one("#tabs", Vertical)
        assert isinstance(analytics, Vertical)
        logs = self.query_one("#logs-pane", ScrollableContainer)
        assert isinstance(logs, ScrollableContainer)
        analytics.display = not self.show_logs
        logs.display = self.show_logs

    def action_toggle_pane(self) -> None:
        self.show_logs = not self.show_logs
        self._apply_pane_visibility()

    # -- actions -----------------------------------------------------------

    def action_detach(self) -> None:
        """Close the dashboard, leave the server running in the background."""
        self.exit()

    def action_quit_server(self) -> None:
        """Stop the server gracefully, then exit the dashboard."""
        if self._attached:
            self.exit()
            return
        self._supervisor.stop()
        self.exit()

    def action_toggle_server(self) -> None:
        """Toggle the server: stop if running, start if stopped."""
        if self._attached:
            self.notify("Detach to leave the running server unchanged.")
            return
        if self._supervisor.is_running:
            self._supervisor.stop()
        else:
            _ = self._supervisor.start()

    def action_restart_server(self) -> None:
        """Restart the server, reloading settings and code on the next loop."""
        if self._attached:
            self.notify("Restart is available from the server-owning dashboard.")
            return
        self._supervisor.restart()

    # -- refresh -----------------------------------------------------------

    def _refresh(self) -> None:
        try:
            snapshot = self._snapshot_provider()
        except (OSError, ValueError) as exc:
            status = self.query_one("#status-bar", Static)
            assert isinstance(status, Static)
            status.update(
                f"status: Attached · telemetry unavailable ({type(exc).__name__})"
            )
            return
        self._update_status_bar(snapshot)
        self._update_stats(snapshot)
        if self.show_logs:
            self._update_logs()
        else:
            self._update_analytics(snapshot)

    def _update_status_bar(self, snapshot: Snapshot) -> None:
        status = self.query_one("#status-bar", Static)
        assert isinstance(status, Static)
        state = "Attached" if self._attached else str(self._supervisor.status)
        uptime = snapshot.get("uptime_s", 0.0)
        if not isinstance(uptime, (int, float)):
            uptime = 0.0
        active = self._supervisor.active_requests
        if self._attached:
            active = snapshot.get("requests_active", 0)
        draining = not self._attached and self._supervisor.draining
        warning = self._supervisor.shutdown_warning_seconds
        started_at = None if self._attached else self._supervisor.drain_started_at
        if draining:
            state = f"Draining ({active} waiting)" if active > 0 else "Draining"
            remaining = self._wrap_up_seconds_remaining(warning, started_at)
            if remaining is not None and remaining > 0:
                state = f"{state} — wrap up in {remaining:.0f}s"
        active_suffix = f" · active: {active}" if active > 0 else ""
        status.update(
            f"status: {state}  ·  uptime: {float(uptime):.0f}s  ·  "
            f"requests: {snapshot.get('requests_total', 0)}  "
            f"(ok {snapshot.get('requests_completed', 0)} / "
            f"err {snapshot.get('requests_failed', 0)}){active_suffix}"
        )

    @staticmethod
    def _wrap_up_seconds_remaining(
        warning_seconds: int, drain_started_at: float | None
    ) -> float | None:
        """Seconds left before the server stops, or None if not draining."""
        if warning_seconds <= 0 or drain_started_at is None:
            return None
        return max(0.0, warning_seconds - (time.monotonic() - drain_started_at))

    def _update_stats(self, snapshot: Snapshot) -> None:
        values = [
            f"{snapshot.get('requests_total', 0)}",
            f"{snapshot.get('requests_completed', 0)}",
            f"{snapshot.get('requests_failed', 0)}",
            f"{snapshot.get('tokens_in', 0)}",
            f"{snapshot.get('tokens_out', 0)}",
            f"{snapshot.get('output_tok_s', 0)}",
            f"{snapshot.get('streaming_bytes_s', 0)}",
            self._maybe(snapshot.get("first_frame_ms")),
            self._maybe(snapshot.get("admission_wait_ms")),
        ]
        for widget, value in zip(self._stat_values, values, strict=False):
            widget.update(value)

    @staticmethod
    def _maybe(value: object) -> str:
        if value is None:
            return "-"
        return f"{value}"

    def _update_analytics(self, snapshot: Snapshot) -> None:
        breakdown_raw = snapshot.get("breakdown")
        breakdown: dict[str, BreakdownStatsSnapshot] = (
            {} if breakdown_raw is None else dict(breakdown_raw)
        )
        _ = self._breakdown_table.clear()
        for key, stats in breakdown.items():
            _ = self._breakdown_table.add_row(
                key,
                f"{stats.get('requests', 0)}",
                f"{stats.get('tokens_in', 0)}",
                f"{stats.get('tokens_out', 0)}",
                self._maybe(stats.get("avg_duration_ms")),
                self._maybe(stats.get("avg_first_frame_ms")),
            )

        history_raw = snapshot.get("history")
        history: list[HistoryEntrySnapshot] = (
            [] if history_raw is None else list(history_raw)
        )
        _ = self._history_table.clear()
        for entry in reversed(history):
            started_at = entry.get("started_at", 0.0)
            if not isinstance(started_at, (int, float)):
                started_at = 0.0
            _ = self._history_table.add_row(
                _format_time(float(started_at)),
                f"{entry.get('provider', '')}",
                f"{entry.get('model', '')}",
                f"{entry.get('wire_api', '')}",
                self._maybe(entry.get("duration_ms")),
                f"{entry.get('tokens_in', 0)}/{entry.get('tokens_out', 0)}",
                self._maybe(entry.get("first_frame_ms")),
                f"{entry.get('outcome', '')}",
            )

    def _update_logs(self) -> None:
        log_text = self.query_one("#logs-text", Static)
        assert isinstance(log_text, Static)
        if self._attached:
            log_text.update("(Logs are available in the server-owning dashboard.)")
            return
        lines: list[str] = []
        for record in log_capture.records()[-LOG_LINES:]:
            level = record.get("level", "INFO")
            message = record.get("message", "")
            trace = record.get("trace")
            trace_payload: dict[str, object] = {}
            if isinstance(trace, dict):
                trace_payload = cast(dict[str, object], trace)
            event = trace_payload.get("event")
            event = event if isinstance(event, str) else None
            tag = f" [{event}]" if event is not None else ""
            lines.append(f"{level}{tag}: {message}")
        text = "\n".join(lines) if len(lines) > 0 else "(no log records yet)"
        log_text.update(text)

    # -- lifecycle ---------------------------------------------------------

    def on_unmount(self) -> None:
        if self._timer is not None:
            self._timer.stop()

    # -- helpers -----------------------------------------------------------


def _format_time(timestamp: float) -> str:
    import time

    return time.strftime("%H:%M:%S", time.localtime(timestamp))


__all__ = ["TextualFCCDashboard"]
