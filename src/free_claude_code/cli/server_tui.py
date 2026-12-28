"""Ncurses health dashboard for the ``fcc-server`` terminal UI (nmtui-style).

Runs on the main thread while the uvicorn server runs on a background thread.
Reads in-memory telemetry (:mod:`free_claude_code.core.server_telemetry`) and
recent log records (:mod:`free_claude_code.core.log_capture`) every refresh and
renders a colourful analytics view plus a toggleable logs view.

The dashboard draws itself with the standard library's ``curses`` module and
supports colour themes via :mod:`free_claude_code.core.tui_themes`. If ``curses``
cannot initialise (missing terminal, no colours), it falls back to the Textual
implementation in :mod:`free_claude_code.cli.server_tui_textual`.

Key bindings:
    ``q``           Stop the server gracefully and exit the process.
    ``Ctrl+C``      Detach the dashboard; the server keeps serving in the
                    background and a hint line shows how to stop it.
    ``s``           Toggle server stop/start.
    ``r``           Restart the server (drain/wait).
    ``l`` / ``t``   Toggle between the analytics and logs panes.
    ``T``           Cycle through colour themes.
"""

import contextlib
import curses
import time
from collections.abc import Callable
from threading import Event
from typing import Protocol

from free_claude_code.core.log_capture import log_capture
from free_claude_code.core.server_telemetry import (
    BreakdownStatsSnapshot,
    HistoryEntrySnapshot,
    Snapshot,
    telemetry,
)
from free_claude_code.core.tui_themes import ThemeRenderer, load_theme, theme_names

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


def wrap_up_seconds_remaining(
    warning_seconds: int, drain_started_at: float | None
) -> float | None:
    """Seconds left before the server stops, or None if not draining."""

    if warning_seconds <= 0 or drain_started_at is None:
        return None
    return max(0.0, warning_seconds - (time.monotonic() - drain_started_at))


def _maybe(value: object) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return f"{value}"
    return str(value)


def format_stat_values(snapshot: Snapshot) -> list[str]:
    """Return the 9 stat values rendered above the tables."""

    return [
        f"{snapshot.get('requests_total', 0)}",
        f"{snapshot.get('requests_completed', 0)}",
        f"{snapshot.get('requests_failed', 0)}",
        f"{snapshot.get('tokens_in', 0)}",
        f"{snapshot.get('tokens_out', 0)}",
        f"{snapshot.get('output_tok_s', 0)}",
        f"{snapshot.get('streaming_bytes_s', 0)}",
        _maybe(snapshot.get("first_frame_ms")),
        _maybe(snapshot.get("admission_wait_ms")),
    ]


def format_status_bar(
    snapshot: Snapshot,
    state: str,
    active_requests: int,
    draining: bool,
    warning_seconds: int,
    drain_started_at: float | None,
    attached: bool,
) -> str:
    """Build the single status line shown under the title."""

    uptime = snapshot.get("uptime_s", 0.0)
    if not isinstance(uptime, (int, float)) or isinstance(uptime, bool):
        uptime = 0.0
    requests = snapshot.get("requests_total", 0)
    completed = snapshot.get("requests_completed", 0)
    failed = snapshot.get("requests_failed", 0)

    display_state = state
    if draining:
        display_state = (
            f"Draining ({active_requests} waiting)"
            if active_requests > 0
            else "Draining"
        )
        remaining = wrap_up_seconds_remaining(warning_seconds, drain_started_at)
        if remaining is not None and remaining > 0:
            display_state = f"{display_state} — wrap up in {remaining:.0f}s"

    active_suffix = f" · active: {active_requests}" if active_requests > 0 else ""
    return (
        f"status: {display_state}  ·  uptime: {float(uptime):.0f}s  ·  requests: "
        f"{requests}  (ok {completed} / err {failed}){active_suffix}"
    )


def format_breakdown_rows(
    breakdown: dict[str, BreakdownStatsSnapshot],
) -> list[list[str]]:
    """Return breakdown table rows, sorted by request count (desc)."""

    rows: list[tuple[int, list[str]]] = []
    for key, stats in breakdown.items():
        requests = stats.get("requests", 0)
        rows.append(
            (
                requests,
                [
                    key,
                    f"{requests}",
                    f"{stats.get('tokens_in', 0)}",
                    f"{stats.get('tokens_out', 0)}",
                    _maybe(stats.get("avg_duration_ms")),
                    _maybe(stats.get("avg_first_frame_ms")),
                ],
            )
        )
    rows.sort(key=lambda item: item[0], reverse=True)
    return [row for _, row in rows]


def format_history_rows(history: list[HistoryEntrySnapshot]) -> list[list[str]]:
    """Return history table rows (newest first)."""

    rows: list[list[str]] = []
    for entry in reversed(history):
        started_at = entry.get("started_at", 0.0)
        if not isinstance(started_at, (int, float)) or isinstance(started_at, bool):
            started_at = 0.0
        rows.append(
            [
                _format_time(float(started_at)),
                f"{entry.get('provider', '')}",
                f"{entry.get('model', '')}",
                f"{entry.get('wire_api', '')}",
                _maybe(entry.get("duration_ms")),
                f"{entry.get('tokens_in', 0)}/{entry.get('tokens_out', 0)}",
                _maybe(entry.get("first_frame_ms")),
                f"{entry.get('outcome', '')}",
            ]
        )
    return rows


def format_log_lines(
    records: list[dict[str, object]], limit: int = LOG_LINES
) -> list[str]:
    """Return the last ``limit`` log lines as plain text."""

    lines: list[str] = []
    for record in records[-limit:]:
        level = record.get("level", "INFO")
        level = level if isinstance(level, str) else "INFO"
        message = record.get("message", "")
        message = message if isinstance(message, str) else str(message)
        trace = record.get("trace")
        trace_payload: dict[str, object] = trace if isinstance(trace, dict) else {}
        event = trace_payload.get("event")
        tag = f" [{event}]" if isinstance(event, str) and event != "" else ""
        lines.append(f"{level}{tag}: {message}")
    return lines


def _format_time(timestamp: float) -> str:
    return time.strftime("%H:%M:%S", time.localtime(timestamp))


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


class FCCDashboard:
    """Ncurses health dashboard for the FCC server (with Textual fallback)."""

    def __init__(
        self,
        supervisor: _SupervisorLike,
        *,
        attached: bool = False,
        snapshot_provider: Callable[[], Snapshot] | None = None,
    ) -> None:
        self._supervisor = supervisor
        self._attached = attached
        self._snapshot_provider = (
            snapshot_provider if snapshot_provider is not None else telemetry.snapshot
        )
        self.show_logs = False
        self._scroll_breakdown = 0
        self._scroll_history = 0
        self._notify_message = ""
        self._notify_until = 0.0
        self._theme_name = "default"
        self._theme_names: list[str] = theme_names()
        self._theme_index = (
            self._theme_names.index(self._theme_name)
            if self._theme_name in self._theme_names
            else 0
        )
        self._renderer: ThemeRenderer | None = None
        self._status_error = ""

    # -- public API -----------------------------------------------------------

    def run(self) -> None:
        """Run the dashboard on the main thread."""

        try:
            curses.wrapper(self._curses_main)
        except (curses.error, OSError) as exc:
            self._run_textual_fallback(exc)

    # -- curses path ------------------------------------------------------------

    def _curses_main(self, stdscr: curses.window) -> None:
        """Main curses loop; runs inside :func:`curses.wrapper`."""

        # Restore/clear any prior terminal state and set up clean input.
        curses.noecho()
        curses.cbreak()
        _ = curses.curs_set(0)
        stdscr.keypad(True)
        stdscr.timeout(int(REFRESH_SECONDS * 1000))

        self._renderer = ThemeRenderer(load_theme())
        self._renderer.apply()
        self._theme_index = (
            self._theme_names.index(self._renderer.theme.name)
            if self._renderer.theme.name in self._theme_names
            else 0
        )

        try:
            while True:
                self._render(stdscr)
                ch = stdscr.getch()
                if ch == -1:
                    continue
                if self._handle_key(ch):
                    return
        except KeyboardInterrupt:
            # Ctrl+C: detach — the server keeps serving in the background.
            return

    def _attr(self, role: str) -> int:
        if self._renderer is None:
            return 0
        return self._renderer.attr(role)

    def _render(self, stdscr: curses.window) -> None:
        try:
            snapshot = self._snapshot_provider()
            self._status_error = ""
        except (OSError, ValueError) as exc:
            snapshot = Snapshot()
            self._status_error = f"{type(exc).__name__}: {exc}"
        self._draw(stdscr, snapshot)
        stdscr.refresh()

    def _draw(self, stdscr: curses.window, snapshot: Snapshot) -> None:
        stdscr.erase()
        maxy, maxx = stdscr.getmaxyx()
        if maxy < 8 or maxx < 40:
            self._waddstr(
                stdscr,
                maxy // 2,
                0,
                "Terminal too small — resize and retry",
                self._attr("status_bar"),
            )
            return

        title_attr = self._attr("title")
        hint = "q stop · ^C detach · s switch · r restart · l logs · T theme"
        if self._attached:
            hint = "q detach · ^C detach · l logs · server keeps running"
        title = "Free Claude Code · Server Health Dashboard" + (
            " · Attached" if self._attached else ""
        )
        self._waddstr(stdscr, 0, 0, title.ljust(maxx - 1), title_attr)
        self._waddstr(stdscr, 1, 0, hint.ljust(maxx - 1), self._attr("help"))

        # -- status bar --
        if self._status_error != "":
            status_text = (
                f"status: Attached · telemetry unavailable ({self._status_error})"
            )
            status_attr = self._attr("log_error")
        else:
            state = self._current_state(snapshot)
            active = self._active_requests(snapshot)
            draining = self._is_draining(snapshot)
            warning = self._shutdown_warning_seconds()
            drain_started_at = None if self._attached else self._drain_started_at()
            status_text = format_status_bar(
                snapshot,
                state,
                active,
                draining,
                warning,
                drain_started_at,
                self._attached,
            )
            status_attr = (
                self._attr("log_warn") if draining else self._attr("status_bar")
            )
        self._waddstr(stdscr, 2, 0, status_text, status_attr)

        # -- transient notify --
        notify_row = 3
        if time.monotonic() < self._notify_until:
            self._waddstr(
                stdscr, notify_row, 0, self._notify_message, self._attr("log_warn")
            )

        # -- stats --
        stats = format_stat_values(snapshot)
        stats_y = notify_row + 2
        self._draw_stats(stdscr, stats_y, stats)

        # -- content --
        content_y = stats_y + 3
        if self.show_logs:
            self._draw_logs(stdscr, content_y, maxy - content_y - 1)
        else:
            self._draw_analytics(stdscr, content_y, maxy - content_y - 1, snapshot)

        # -- footer --
        footer = f"theme: {self._theme_name}   ·   q exit · s start/stop · r restart · l logs · T theme · ^C detach"
        self._waddstr(stdscr, maxy - 1, 0, footer.ljust(maxx - 1), self._attr("border"))

    def _current_state(self, snapshot: Snapshot) -> str:
        if self._attached:
            return "Attached"
        try:
            raw = self._supervisor.status
            return str(raw)
        except AttributeError:
            return "Running"

    def _active_requests(self, snapshot: Snapshot) -> int:
        if self._attached:
            active = snapshot.get("requests_active", 0)
            return active
        try:
            return self._supervisor.active_requests
        except AttributeError:
            return 0

    def _is_draining(self, snapshot: Snapshot) -> bool:
        if self._attached:
            return False
        try:
            return self._supervisor.draining
        except AttributeError:
            return False

    def _shutdown_warning_seconds(self) -> int:
        try:
            value = self._supervisor.shutdown_warning_seconds
            return value if value is not None else 0
        except AttributeError:
            return 0

    def _drain_started_at(self) -> float | None:
        try:
            return self._supervisor.drain_started_at
        except AttributeError:
            return None

    def _draw_stats(self, stdscr: curses.window, y: int, values: list[str]) -> None:
        """Draw one row of stat label/value pairs across the width."""

        maxy, maxx = stdscr.getmaxyx()
        if y >= maxy:
            return
        col_width = max(18, maxx // len(STAT_LABELS))
        for index, label in enumerate(STAT_LABELS):
            x = index * col_width
            if x >= maxx:
                return
            value = values[index] if index < len(values) else "-"
            self._waddstr(stdscr, y, x, label, self._attr("stat_label"))
            self._waddstr(stdscr, y + 1, x, value, self._attr("stat_value"))

    def _draw_analytics(
        self, stdscr: curses.window, y: int, height: int, snapshot: Snapshot
    ) -> None:
        """Draw the provider/model breakdown and recent history tables."""

        maxy, _maxx = stdscr.getmaxyx()
        breakdown_raw = snapshot.get("breakdown")
        breakdown: dict[str, BreakdownStatsSnapshot] = (
            dict(breakdown_raw) if isinstance(breakdown_raw, dict) else {}
        )
        history_raw = snapshot.get("history")
        history: list[HistoryEntrySnapshot] = (
            list(history_raw) if isinstance(history_raw, list) else []
        )

        breakdown_rows = format_breakdown_rows(breakdown)
        history_rows = format_history_rows(history)

        # Breakdown table gets roughly 60% of the height, history the rest.
        breakdown_height = max(3, int(height * 0.6))
        history_height = max(2, height - breakdown_height)

        self._waddstr(
            stdscr, y, 0, "Provider / model breakdown", self._attr("stat_label")
        )
        self._draw_table(
            stdscr,
            y + 1,
            breakdown_height - 1,
            BREAKDOWN_COLUMNS,
            breakdown_rows,
            self._scroll_breakdown,
        )

        history_y = y + breakdown_height + 1
        if history_y < maxy - 1:
            self._waddstr(
                stdscr, history_y, 0, "Recent request history", self._attr("stat_label")
            )
            self._draw_table(
                stdscr,
                history_y + 1,
                history_height - 1,
                HISTORY_COLUMNS,
                history_rows,
                self._scroll_history,
            )

    def _draw_table(
        self,
        stdscr: curses.window,
        y: int,
        height: int,
        columns: tuple[str, ...],
        rows: list[list[str]],
        scroll: int,
    ) -> None:
        """Draw one table; scrolling adjusts which rows are visible."""

        maxy, _maxx = stdscr.getmaxyx()
        if height < 1 or y >= maxy:
            return

        widths = self._column_widths(columns, rows, _maxx)

        header_row = y
        x = 0
        for header, width in zip(columns, widths, strict=True):
            self._waddstr(stdscr, header_row, x, header, self._attr("table_header"))
            x += width

        # Clamp scroll to valid range.
        max_scroll = max(0, len(rows) - max(0, height - 1))
        if scroll > max_scroll:
            scroll = max_scroll
            # persist the clamped scroll for next draw
            if columns is BREAKDOWN_COLUMNS:
                self._scroll_breakdown = scroll
            else:
                self._scroll_history = scroll

        visible = rows[scroll : scroll + max(0, height - 1)]
        for row_index, row in enumerate(visible):
            row_y = header_row + 1 + row_index
            if row_y >= maxy:
                break
            attr = self._attr("table_row_alt" if row_index % 2 != 0 else "table_row")
            x = 0
            for cell, width in zip(row, widths, strict=True):
                if cell != "":
                    self._waddstr(stdscr, row_y, x, cell, attr)
                x += width

    def _column_widths(
        self, columns: tuple[str, ...], rows: list[list[str]], maxx: int
    ) -> list[int]:
        """Compute per-column widths that sum to maxx."""

        if len(columns) == 0:
            return []
        base = max(2, maxx // (len(columns) + 1))
        widths = [base] * len(columns)
        # Give the first column the remaining width (provider/model text).
        first_width = maxx - sum(widths[1:])
        first_width = max(first_width, maxx // 3)
        widths[0] = first_width
        # Ensure total fits; shave from first column if over.
        total = sum(widths)
        while total > maxx and widths[0] > 8:
            widths[0] -= 1
            total -= 1
        return widths

    def _draw_logs(self, stdscr: curses.window, y: int, height: int) -> None:
        """Draw the logs pane (last N log lines)."""

        self._waddstr(stdscr, y, 0, "Recent server logs", self._attr("stat_label"))
        lines = format_log_lines(log_capture.records(), LOG_LINES)
        # Show the tail, newest last.
        start = max(0, len(lines) - max(0, height - 1))
        visible = lines[start:]
        for index, line in enumerate(visible):
            row_y = y + 1 + index
            if row_y >= stdscr.getmaxyx()[0]:
                break
            self._waddstr(stdscr, row_y, 0, line, self._attr("logs"))

    def _handle_key(self, ch: int) -> bool:
        """Handle a keypress; return True if the dashboard should exit."""

        if ch == -1:
            return False

        if ch in (ord("q"), ord("Q")):
            if self._attached:
                # Detach — leave the server running.
                return True
            self._supervisor.stop()
            return True

        if ch == 3:  # Ctrl+C
            # Detach — leave the server running.
            return True

        if ch in (ord("l"), ord("L"), ord("t")):
            self.show_logs = not self.show_logs
            self._scroll_breakdown = 0
            self._scroll_history = 0
            return False

        if ch in (ord("s"), ord("S")):
            if self._attached:
                self._notify("Detach to leave the running server unchanged.")
                return False
            if self._supervisor.is_running:
                self._supervisor.stop()
            else:
                _ = self._supervisor.start()
            return False

        if ch in (ord("r"), ord("R")):
            if self._attached:
                self._notify("Restart is available from the server-owning dashboard.")
                return False
            self._supervisor.restart()
            return False

        if ch == ord("T"):
            self._cycle_theme()
            return False

        if ch == curses.KEY_UP:
            if self.show_logs:
                pass
            else:
                self._scroll_breakdown = max(0, self._scroll_breakdown - 1)
            return False

        if ch == curses.KEY_DOWN:
            if not self.show_logs:
                self._scroll_breakdown += 1
            return False

        if ch == curses.KEY_PPAGE:
            if not self.show_logs:
                self._scroll_breakdown = max(0, self._scroll_breakdown - 5)
            return False

        if ch == curses.KEY_NPAGE:
            if not self.show_logs:
                self._scroll_breakdown += 5
            return False

        if ch == curses.KEY_RESIZE:
            return False

        return False

    def _cycle_theme(self) -> None:
        """Rotate to the next built-in/config theme."""

        if len(self._theme_names) == 0:
            return
        self._theme_index = (self._theme_index + 1) % len(self._theme_names)
        self._theme_name = self._theme_names[self._theme_index]
        self._renderer = ThemeRenderer(load_theme(self._theme_name))
        self._renderer.apply()
        self._notify(f"Theme: {self._theme_name}")

    def _notify(self, message: str) -> None:
        self._notify_message = message
        self._notify_until = time.monotonic() + 2.5

    # -- helpers --

    def _waddstr(
        self, stdscr: curses.window, y: int, x: int, text: str, attr: int
    ) -> None:
        """Safe-write text, clamping to window bounds and clipping."""

        try:
            maxy, maxx = stdscr.getmaxyx()
        except curses.error:
            return
        if y < 0 or y >= maxy or x < 0 or x >= maxx:
            return
        # Leave one column on each edge to avoid bottom-right-corner errors.
        max_len = maxx - x - 1
        if max_len <= 0:
            return
        if text == "":
            return
        text = text[:max_len]
        with contextlib.suppress(curses.error):
            stdscr.addstr(y, x, text, attr)

    # -- Textual fallback --

    def _run_textual_fallback(self, cause: Exception) -> None:
        """Fall back to the Textual dashboard when curses cannot initialise."""

        try:
            from free_claude_code.cli.server_tui_textual import TextualFCCDashboard
        except ImportError:
            # Textual is not installed either; surface the curses failure.
            raise RuntimeError(
                "The terminal UI requires curses (stdlib) or textual; "
                f"neither is available (curses error: {cause})."
            ) from cause

        app = TextualFCCDashboard(
            self._supervisor,
            attached=self._attached,
            snapshot_provider=self._snapshot_provider,
        )
        _ = app.run()


__all__ = ["FCCDashboard"]
