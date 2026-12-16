"""Claude owns permission options and prompt interpretation."""

import json
import os
from pathlib import Path

import pytest

from tests.cli.conftest import LaunchCapture
from tests.cli.test_launcher_workflow import launch


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--permission-mode", "auto", "fix tests"],
        ["--permission-mode=acceptEdits", "fix tests"],
        ["--dangerously-skip-permissions", "fix tests"],
        ["--permission-mode"],
        ["--", "--permission-mode=auto"],
        ["explain --permission-mode auto"],
    ],
)
def test_claude_owns_permission_selection(
    args: list[str], launch_capture: LaunchCapture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("CLAUDE_CODE_AUTO_MODE_SERVER", raising=False)
    launch("claude", args)
    assert launch_capture.commands == [["claude", *args]]
    env = launch_capture.environments[0]
    assert env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:8182"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "launcher-test-token"
    assert env["CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY"] == "1"
    assert env["CLAUDE_CODE_DISABLE_ADVISOR_TOOL"] == "1"
    assert "CLAUDE_CODE_AUTO_MODE_SERVER" not in env
    # Claude drops host-managed credentials from background agents.
    assert "CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST" not in env


@pytest.mark.parametrize(
    "settings",
    [
        "config/settings.json",
        "project/.claude/settings.json",
        "project/.claude/settings.local.json",
    ],
)
def test_claude_refuses_settings_env_that_bypasses_fcc(
    settings: str,
    launch_capture: LaunchCapture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    (tmp_path / "project").mkdir()
    monkeypatch.chdir(tmp_path / "project")
    path = tmp_path / settings
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "env": {
                    "ANTHROPIC_BASE_URL": "https://openrouter.ai/api",
                    "CLAUDE_CODE_USE_BEDROCK": "1",
                    "API_TIMEOUT_MS": "1000",
                }
            }
        ),
        encoding="utf-8",
    )
    launch("claude", [], exit_code=1)
    assert launch_capture.commands == []
    error = capsys.readouterr().err
    assert f"{path}: ANTHROPIC_BASE_URL, CLAUDE_CODE_USE_BEDROCK" in error
    assert "API_TIMEOUT_MS" not in error


@pytest.mark.parametrize(
    "source",
    [
        '{"env": {"API_TIMEOUT_MS": "1000", "CLAUDE_CODE_USE_POWERSHELL_TOOL": "1"}}',
        '["not", "settings"]',
        "{",
    ],
)
def test_claude_starts_when_settings_do_not_route_requests(
    source: str,
    launch_capture: LaunchCapture,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    (tmp_path / "config").mkdir()
    (tmp_path / "config/settings.json").write_text(source, encoding="utf-8")
    launch("claude", [])
    assert launch_capture.commands == [["claude"]]


@pytest.mark.parametrize("retry_value", [None, "1"])
def test_claude_launch_extends_waiting_without_changing_retries(
    launch_capture: LaunchCapture,
    monkeypatch: pytest.MonkeyPatch,
    retry_value: str | None,
) -> None:
    expected = {
        "CLAUDE_ENABLE_STREAM_WATCHDOG": "0",
        "CLAUDE_ENABLE_BYTE_WATCHDOG": "0",
        "API_FORCE_IDLE_TIMEOUT": "0",
        "API_TIMEOUT_MS": "2147483647",
    }
    for name in expected:
        monkeypatch.setenv(name, "1")
    retry_keys = (
        "CLAUDE_CODE_MAX_RETRIES",
        "CLAUDE_CODE_RETRY_WATCHDOG",
        "CLAUDE_CODE_NONSTREAMING_TIMEOUT_RETRIES",
    )
    for name in retry_keys:
        if retry_value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, retry_value)
    monkeypatch.setenv("BASH_DEFAULT_TIMEOUT_MS", "120000")

    launch("claude", [])

    env = launch_capture.environments[0]
    assert {name: env[name] for name in expected} == expected
    assert env["BASH_DEFAULT_TIMEOUT_MS"] == "120000"
    for name in retry_keys:
        if retry_value is None:
            assert name not in env
        else:
            assert env[name] == retry_value
    for name in expected:
        assert os.environ[name] == "1"


@pytest.mark.parametrize(
    ("configured", "expected"),
    [
        (None, None),
        ("190000", None),
        ("500000", "500000"),
    ],
)
def test_claude_launcher_does_not_force_legacy_compact_window(
    configured: str | None,
    expected: str | None,
    launch_capture: LaunchCapture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if configured is None:
        monkeypatch.delenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", raising=False)
    else:
        monkeypatch.setenv("CLAUDE_CODE_AUTO_COMPACT_WINDOW", configured)

    launch("claude", [])

    env = launch_capture.environments[0]
    if expected is None:
        assert "CLAUDE_CODE_AUTO_COMPACT_WINDOW" not in env
    else:
        assert env["CLAUDE_CODE_AUTO_COMPACT_WINDOW"] == expected
