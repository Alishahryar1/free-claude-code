from __future__ import annotations

from unittest.mock import patch

import pytest

from free_claude_code.cli import session_dashboard
from free_claude_code.core.json_types import JsonObject


def _session_health(_url: str) -> tuple[JsonObject, None]:
    return (
        {
            "health": "healthy",
            "totals": {"sessions": 1, "requests": 3, "errors": 0},
            "sessions": [
                {
                    "id": "tmux:%4",
                    "client": "Claude Code",
                    "status": "streaming",
                    "health": "healthy",
                    "model": "groq/llama-4",
                    "models": ["groq/llama-4"],
                    "requests": 3,
                    "errors": 0,
                    "last_activity_at": "2026-12-19T12:34:56+00:00",
                }
            ],
        },
        None,
    )


def test_dashboard_renders_live_session_details_and_q_exits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        session_dashboard,
        "_fetch_session_health",
        _session_health,
    )
    keys: list[str] = ["q"]

    session_dashboard.run_session_dashboard(
        "http://127.0.0.1:8082",
        read_key=lambda _timeout: keys.pop(0),
    )

    output = capsys.readouterr().out
    assert "FCC  /  SESSION HEALTH" in output
    assert "Claude Code" in output
    assert "groq/llama-4" in output
    assert "q  exit dashboard" in output
    assert "\x1b[?1049l" in output


def test_ctrl_c_detaches_without_stopping_the_server(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def empty_session_health(_url: str) -> tuple[JsonObject, None]:
        return {"totals": {}, "sessions": []}, None

    monkeypatch.setattr(
        session_dashboard,
        "_fetch_session_health",
        empty_session_health,
    )

    def interrupt(_timeout: float) -> None:
        raise KeyboardInterrupt

    session_dashboard.run_session_dashboard(
        "http://127.0.0.1:8082",
        read_key=interrupt,
    )

    assert "\x1b[?1049l" in capsys.readouterr().out


def test_terminal_entrypoint_attaches_dashboard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from free_claude_code.cli import entrypoints

    monkeypatch.delenv("FCC_SERVER_TERMINAL_DASHBOARD", raising=False)

    class Interactive:
        @staticmethod
        def isatty() -> bool:
            return True

    with (
        patch.object(entrypoints.sys, "stdin", Interactive()),
        patch.object(entrypoints.sys, "stdout", Interactive()),
        patch(
            "free_claude_code.cli.session_dashboard.serve_session_dashboard"
        ) as dashboard,
    ):
        entrypoints.serve(())

    dashboard.assert_called_once_with()


def test_dashboard_owner_disables_browser_handoff(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from free_claude_code.cli import commands, entrypoints

    monkeypatch.setenv("FCC_SERVER_TERMINAL_DASHBOARD", "1")
    with patch.object(commands, "serve") as command:
        entrypoints.serve(["--auto-started"])

    command.assert_called_once_with(console_logging=False, open_admin_browser=False)
