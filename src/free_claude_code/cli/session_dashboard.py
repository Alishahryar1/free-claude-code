"""Terminal attachment to the single FCC server's live session-health view."""

import json
import os
import select
import shutil
import sys
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from urllib.error import HTTPError
from urllib.request import Request

from free_claude_code.cli.launchers.common import ensure_proxy_available
from free_claude_code.cli.local_http import open_local_request
from free_claude_code.config.loader import get_settings
from free_claude_code.config.server_urls import local_proxy_root_url
from free_claude_code.core.json_types import JsonObject, JsonValue

POLL_INTERVAL_SECONDS = 2.0
SESSION_HEALTH_PATH = "/admin/api/session-health"


def serve_session_dashboard() -> None:
    """Attach this terminal to FCC without taking server ownership."""

    settings = get_settings()
    proxy_root_url = local_proxy_root_url(settings)
    owner_env = dict(os.environ)
    owner_env["FCC_SERVER_TERMINAL_DASHBOARD"] = "1"
    error = ensure_proxy_available(proxy_root_url, env=owner_env)
    if error is not None and error != "":
        print(error, file=sys.stderr)
        raise SystemExit(1)
    run_session_dashboard(proxy_root_url)


def run_session_dashboard(
    proxy_root_url: str,
    *,
    poll_interval: float = POLL_INTERVAL_SECONDS,
    read_key: Callable[[float], str | None] | None = None,
) -> None:
    """Render the health endpoint until q or Ctrl-C detaches this terminal."""

    if read_key is None:
        key_reader = _terminal_key_reader()
        read_key = key_reader.__enter__()
    else:
        key_reader = None

    try:
        _ = sys.stdout.write("\x1b[?1049h\x1b[?25l")
        _ = sys.stdout.flush()
        while True:
            snapshot, error = _fetch_session_health(proxy_root_url)
            _render_dashboard(proxy_root_url, snapshot, error)
            try:
                key = read_key(poll_interval)
            except KeyboardInterrupt:
                return
            if key in {"\x03", "\x04"} or (key is not None and key.lower() == "q"):
                return
    finally:
        if key_reader is not None:
            _ = key_reader.__exit__(None, None, None)
        _ = sys.stdout.write("\x1b[?25h\x1b[?1049l")
        _ = sys.stdout.flush()


def _fetch_session_health(
    proxy_root_url: str,
) -> tuple[JsonObject | None, str | None]:
    request = Request(
        f"{proxy_root_url.rstrip('/')}{SESSION_HEALTH_PATH}",
        headers={"Cache-Control": "no-store"},
    )
    try:
        with open_local_request(request, timeout=1.5) as response:
            payload: JsonValue = json.loads(response.read())
    except HTTPError as exc:
        if exc.code == 404:
            return None, "Session health is unavailable in this running server build."
        return None, f"Session health returned HTTP {exc.code}."
    except OSError, json.JSONDecodeError:
        return None, "Could not read session health from the local FCC server."
    if not isinstance(payload, dict):
        return None, "FCC returned an invalid session-health response."
    return payload, None


def _render_dashboard(
    proxy_root_url: str,
    snapshot: Mapping[str, JsonValue] | None,
    error: str | None,
) -> None:
    width = max(60, shutil.get_terminal_size((100, 24)).columns)
    output = [
        "\x1b[H\x1b[2J",
        "FCC  /  SESSION HEALTH",
        f"Server: {_terminal_text(proxy_root_url, width - 9)}",
        "-" * width,
    ]
    if error is not None:
        output.extend((f"  {error}", ""))
    elif snapshot is not None:
        totals_value = snapshot.get("totals")
        totals = totals_value if isinstance(totals_value, dict) else {}
        output.append(
            "  "
            f"{_value(totals.get('sessions'))} sessions   "
            f"{_value(totals.get('requests'))} requests   "
            f"{_value(totals.get('errors'))} errors   "
            f"overall {_terminal_text(_value(snapshot.get('health')), 20)}"
        )
        output.append("")
        output.extend(_render_sessions(snapshot, width))
    output.extend(("", "q  exit dashboard    Ctrl-C  detach    Server keeps running"))
    _ = sys.stdout.write("\n".join(output))
    _ = sys.stdout.flush()


def _render_sessions(snapshot: Mapping[str, JsonValue], width: int) -> list[str]:
    sessions_value = snapshot.get("sessions")
    sessions = (
        [session for session in sessions_value if isinstance(session, dict)]
        if isinstance(sessions_value, list)
        else []
    )
    if len(sessions) == 0:
        return ["  No terminal sessions are currently connected."]

    fixed_widths = (18, 12, 9, 6, 6, 12)
    fixed_total = sum(fixed_widths) + len(fixed_widths) * 2
    model_width = max(8, width - fixed_total - 2)
    widths = (*fixed_widths[:3], model_width, *fixed_widths[3:])
    headers = (
        "TERMINAL",
        "STATUS",
        "HEALTH",
        "MODEL",
        "REQS",
        "ERRORS",
        "LAST ACTIVITY",
    )
    lines = ["  " + _table_row(headers, widths), "  " + "-" * (width - 2)]
    for session in sessions:
        model = session.get("models")
        active_models = (
            ", ".join(str(item) for item in model)
            if isinstance(model, list) and len(model) > 0
            else _value(session.get("model"))
        )
        if active_models == "":
            active_models = "—"
        activity = session.get("last_activity_at")
        if activity is None or activity == "":
            activity = session.get("last_seen_at")
        values = (
            _value(session.get("client")),
            _value(session.get("status")),
            _value(session.get("health")),
            active_models,
            _value(session.get("requests")),
            _value(session.get("errors")),
            _short_time(activity),
        )
        lines.append("  " + _table_row(values, widths))
        lines.append(
            "  id: "
            + _terminal_text(_value(session.get("id")), 300)
            + " | model: "
            + _terminal_text(active_models, 300)
        )
    return lines


def _table_row(values: tuple[str, ...], widths: tuple[int, ...]) -> str:
    cells = [
        _terminal_text(value, width).ljust(width)
        for value, width in zip(values, widths, strict=True)
    ]
    return "  ".join(cells).rstrip()


def _value(value: object) -> str:
    return "" if value is None else str(value)


def _short_time(value: object) -> str:
    text = _value(value)
    if len(text) >= 19:
        return text[11:19]
    return text if text != "" else "—"


def _terminal_text(value: str, width: int) -> str:
    printable = "".join(character for character in value if character.isprintable())
    if len(printable) <= width:
        return printable
    if width <= 1:
        return printable[:width]
    return printable[: width - 1] + "…"


@contextmanager
def _terminal_key_reader() -> Generator[Callable[[float], str | None]]:
    if os.name == "nt":
        import msvcrt

        def read_windows_key(timeout: float) -> str | None:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                if msvcrt.kbhit():
                    return msvcrt.getwch()
                time.sleep(0.05)
            return None

        yield read_windows_key
        return

    import termios
    import tty

    descriptor = sys.stdin.fileno()
    original = termios.tcgetattr(descriptor)
    _ = tty.setcbreak(descriptor)

    def read_posix_key(timeout: float) -> str | None:
        readable, _writable, _exceptional = select.select(
            [descriptor], list[int](), list[int](), timeout
        )
        if len(readable) == 0:
            return None
        return os.read(descriptor, 1).decode("utf-8", errors="ignore")

    try:
        yield read_posix_key
    finally:
        termios.tcsetattr(descriptor, termios.TCSADRAIN, original)
