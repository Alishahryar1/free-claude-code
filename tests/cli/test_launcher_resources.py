"""Observe configuration while children run and after launch scopes unwind."""

import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from typing import Never
from unittest.mock import Mock, patch

import pytest

from free_claude_code.cli.launchers import common
from free_claude_code.config.paths import launcher_temp_dir_path
from free_claude_code.core.json_types import JsonValue
from free_claude_code.harnesses import resources
from free_claude_code.harnesses.resources import LaunchResources
from tests.cli.conftest import LaunchCapture
from tests.cli.launchers import LAUNCHERS, launch

FILE_LAUNCHERS = ("codex", "opencode", "cline", "hermes", "dsh", "aider")


@pytest.mark.parametrize("name", FILE_LAUNCHERS)
def test_private_files_live_until_child_exit(
    name: str, launch_capture: LaunchCapture
) -> None:
    paths: list[Path] = []

    def inspect(command: object, env: object) -> None:
        paths.extend(
            path for path in launcher_temp_dir_path().rglob("*") if path.is_file()
        )
        assert len(paths) > 0
        if os.name != "nt":
            assert all(path.stat().st_mode & 0o777 == 0o600 for path in paths)
            assert all(path.parent.stat().st_mode & 0o777 == 0o700 for path in paths)

    launch_capture.on_start = inspect
    launch(name, [])
    assert all(not path.exists() for path in paths)
    assert list(launcher_temp_dir_path().iterdir()) == []


@pytest.mark.parametrize("name", FILE_LAUNCHERS)
@pytest.mark.parametrize(
    "failure", (PermissionError("cannot start"), KeyboardInterrupt())
)
def test_cleanup_on_process_start_failure(
    name: str, failure: BaseException, launch_capture: LaunchCapture
) -> None:
    def fail_start(command: object, env: object) -> Never:
        assert any(launcher_temp_dir_path().rglob("*"))
        raise failure

    launch_capture.on_start = fail_start
    if isinstance(failure, KeyboardInterrupt):
        with pytest.raises(KeyboardInterrupt):
            LAUNCHERS[name]([])
    else:
        launch(name, [], exit_code=1)
    assert list(launcher_temp_dir_path().iterdir()) == []


def test_cleanup_after_partial_configuration(launch_capture: LaunchCapture) -> None:
    original = resources.LaunchResources.write_json

    def fail_second(self: LaunchResources, filename: str, payload: JsonValue) -> Path:
        if filename == "settings/models.json":
            raise PermissionError("failed second write")
        return original(self, filename, payload)

    with patch.object(resources.LaunchResources, "write_json", fail_second):
        launch("cline", [], exit_code=1)
    assert launch_capture.commands == []
    assert list(launcher_temp_dir_path().iterdir()) == []


@pytest.mark.skipif(sys.platform != "win32", reason="Windows ACL inheritance")
def test_windows_shared_base_inherits_parent_access(tmp_path: Path) -> None:
    # An owner-only base locks out normal runs once an elevated run owns it.
    with ExitStack() as stack:
        assert LaunchResources(stack).directory.is_dir()
    saved = tmp_path / "acl"
    _ = subprocess.run(
        ["icacls", str(launcher_temp_dir_path()), "/save", str(saved)],
        capture_output=True,
        check=True,
    )
    sddl = saved.read_text(encoding="utf-16-le")
    # Python's 0o700 ACL is protected (D:P); some runners never show (I) flags.
    assert "D:P" not in sddl, sddl


def test_cleanup_after_directory_creation_error(launch_capture: LaunchCapture) -> None:
    with patch.object(
        resources.tempfile,
        "TemporaryDirectory",
        side_effect=PermissionError("no directory"),
    ):
        launch("codex", [], exit_code=1)
    assert launch_capture.commands == []


def test_nested_launches_keep_independent_live_catalogs(
    launch_capture: LaunchCapture,
) -> None:
    outer: list[Path] = []

    def nested(command: object, env: object) -> None:
        outer.extend(launcher_temp_dir_path().glob("*/model-catalog.json"))
        assert len(outer) == 1

        def inspect_inner(inner_command: object, inner_env: object) -> None:
            paths = list(launcher_temp_dir_path().glob("*/model-catalog.json"))
            assert len(paths) == 2
            assert outer[0].is_file()

        launch_capture.on_start = inspect_inner
        launch("codex", [])
        assert outer[0].is_file()

    launch_capture.on_start = nested
    launch("codex", [])
    assert not outer[0].exists()


def test_interrupt_kills_and_waits_for_registered_child_before_cleanup(
    launch_capture: LaunchCapture,
) -> None:
    process = Mock(pid=12345)
    process.wait = Mock(side_effect=(KeyboardInterrupt(), 0))
    events: list[str] = []

    def kill(pid: int) -> None:
        assert pid == 12345
        assert len(list(launcher_temp_dir_path().glob("*/model-catalog.json"))) > 0
        events.append("kill")

    def side_effect_2(pid: object) -> None:
        events.append("register")

    def side_effect_3(pid: object) -> None:
        events.append("unregister")

    with (
        patch.object(common.subprocess, "Popen", return_value=process),
        patch.object(common, "register_pid", side_effect=side_effect_2),
        patch.object(common, "kill_pid_tree_best_effort", side_effect=kill),
        patch.object(
            common,
            "unregister_pid",
            side_effect=side_effect_3,
        ),
        pytest.raises(KeyboardInterrupt),
    ):
        LAUNCHERS["codex"]([])
    assert events == ["register", "kill", "unregister"]
    assert process.wait.call_count == 2
    assert list(launcher_temp_dir_path().iterdir()) == []


@pytest.mark.parametrize("name", ("claude", "pi", "grok", "muse"))
def test_environment_only_harnesses_allocate_no_directory(
    name: str, launch_capture: LaunchCapture
) -> None:
    launch(name, [])
    assert not launcher_temp_dir_path().exists()
