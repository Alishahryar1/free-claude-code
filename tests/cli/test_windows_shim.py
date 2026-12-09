"""Tests for the Windows ``.cmd`` launcher dispatcher."""

import os
import subprocess
import sys
from collections.abc import Callable

import pytest

import free_claude_code.cli.windows_shim as windows_shim
from free_claude_code.core.version import package_version


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "free_claude_code.cli.windows_shim", *args],
        check=False,
        capture_output=True,
        text=True,
    )


def test_dispatches_command_and_arguments() -> None:
    result = _run("fcc-server", "--version")

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == f"free-claude-code {package_version()}"


def test_rejects_unknown_command() -> None:
    result = _run("fcc-does-not-exist")

    assert result.returncode != 0
    assert "fcc-does-not-exist" in result.stderr


def test_requires_a_command_name() -> None:
    result = _run()

    assert result.returncode != 0
    assert "usage" in result.stderr


class _FakeEntryPoint:
    def load(self) -> Callable[[], None]:
        return lambda: None


def test_marks_shim_launches(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_entry_points(**_kwargs: object) -> list[_FakeEntryPoint]:
        return [_FakeEntryPoint()]

    monkeypatch.setattr(windows_shim, "entry_points", fake_entry_points)
    monkeypatch.setattr(sys, "argv", ["windows_shim", "fcc-doctor"])
    monkeypatch.delenv("FCC_LAUNCH_SHIM", raising=False)
    try:
        windows_shim.main()
        assert os.environ["FCC_LAUNCH_SHIM"] == "1"
    finally:
        os.environ.pop("FCC_LAUNCH_SHIM", None)
