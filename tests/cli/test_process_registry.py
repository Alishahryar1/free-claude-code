import os
import subprocess
from typing import Never
from unittest.mock import patch

import pytest


def test_process_registry_only_stops_remaining_nonzero_pids() -> None:
    from free_claude_code.cli import process_registry as pr

    with patch.object(pr, "kill_pid_tree_best_effort") as stop:
        pr.register_pid(0)
        pr.kill_all_best_effort()
        stop.assert_not_called()
        pr.register_pid(12345)
        pr.register_pid(99999)
        pr.unregister_pid(0)
        pr.unregister_pid(12345)
        pr.kill_all_best_effort()
        pr.kill_all_best_effort()
        stop.assert_called_once_with(99999)


def test_process_registry_ensure_atexit_idempotent() -> None:
    """Second call to ensure_atexit_registered is idempotent."""
    from free_claude_code.cli import process_registry as pr

    pr.ensure_atexit_registered()
    pr.ensure_atexit_registered()
    # Should not raise; atexit handler registered once


def test_process_registry_kill_all_exception_logged_no_raise(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exception in os.kill/taskkill is logged but does not raise."""
    from free_claude_code.cli import process_registry as pr

    monkeypatch.setattr(pr, "_pids", {99999})
    monkeypatch.setattr(os, "name", "posix", raising=False)

    def _kill_raises(pid: object, sig: object) -> Never:
        raise ProcessLookupError("no such process")

    with patch("os.kill", _kill_raises):
        pr.kill_all_best_effort()
    # Should not raise


def test_process_registry_kill_all_best_effort_windows_noop_when_taskkill_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from free_claude_code.cli import process_registry as pr

    # Simulate windows path in a stable way.
    monkeypatch.setattr(pr, "_pids", {12345})
    monkeypatch.setattr(os, "name", "nt", raising=False)

    # If taskkill isn't callable, we still should not crash.
    import subprocess

    def _boom(*args: object, **kwargs: object) -> Never:
        raise FileNotFoundError("taskkill missing")

    monkeypatch.setattr(subprocess, "run", _boom)
    pr.kill_all_best_effort()


def test_process_registry_kill_pid_tree_windows_uses_taskkill(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from free_claude_code.cli import process_registry as pr

    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    monkeypatch.setattr(subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False)
    monkeypatch.setattr(os, "name", "nt", raising=False)

    def record_call(*args: object, **kwargs: object) -> None:
        calls.append((args, kwargs))

    monkeypatch.setattr(subprocess, "run", record_call)

    pr.kill_pid_tree_best_effort(12345)

    assert len(calls) > 0
    assert calls[0][0][0] == ["taskkill", "/PID", "12345", "/T", "/F"]
