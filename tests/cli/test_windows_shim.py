"""Tests for the Windows ``.cmd`` launcher dispatcher."""

import subprocess
import sys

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
