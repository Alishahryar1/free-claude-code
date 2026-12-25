import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Never

import pytest

from free_claude_code.runtime import native_folder_dialog as native


def run_helper(monkeypatch: pytest.MonkeyPatch, platform: str, *args: str) -> int:
    monkeypatch.setattr(
        native,
        "sys",
        SimpleNamespace(
            platform=platform, argv=["native_folder_dialog", *args], stderr=sys.stderr
        ),
    )
    return native.main()


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_posix_dialog_replaces_helper_without_spawning_child(
    monkeypatch: pytest.MonkeyPatch, platform: str
) -> None:
    calls = []

    def exec_command(path: str, arguments: list[str], *env: object) -> Never:
        calls.append((path, arguments, env))
        raise SystemExit(0)

    def nested_child(*args: object, **kwargs: object) -> Never:
        pytest.fail("Native dialog must replace the owned helper process")

    monkeypatch.setattr(native.os, "execv", exec_command)
    monkeypatch.setattr(native.os, "execve", exec_command)
    monkeypatch.setattr(subprocess, "run", nested_child)

    def replace_which(_: object) -> str:
        return "/usr/bin/zenity"

    monkeypatch.setattr(native.shutil, "which", replace_which)
    with pytest.raises(SystemExit):
        _ = run_helper(monkeypatch, platform)
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("platform", "status", "output", "diagnostic", "expected"),
    [
        ("linux", 0, "/tmp/project café \n\n", "", "/tmp/project café \n"),
        ("linux", 1, "", "", None),
        ("linux", 1, "", "Gtk-WARNING: optional theme is missing", None),
        (
            "linux",
            0,
            "/tmp/project\n",
            "optional component cannot open display",
            "/tmp/project",
        ),
        ("darwin", 0, "/tmp/project café \n\n", "", "/tmp/project café \n"),
        ("darwin", 0, "\n", "", None),
    ],
)
def test_native_selection_preserves_paths_and_normal_cancel(
    platform: str, status: int, output: str, diagnostic: str, expected: str | None
) -> None:
    assert (
        native.decode_result(
            output.encode(), diagnostic.encode(), status, platform=platform
        )
        == expected
    )


@pytest.mark.parametrize(
    "diagnostic",
    [
        "Gtk-WARNING: cannot open display",
        "Failed to open display",
        "Could not connect to display",
    ],
)
def test_linux_display_failure_is_not_user_cancellation(diagnostic: str) -> None:
    with pytest.raises(RuntimeError, match=diagnostic):
        _ = native.decode_result(b"", diagnostic.encode(), 1, platform="linux")


def test_linux_uses_installed_tool_arguments_and_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    calls: list[tuple[str, list[str], dict[str, str]]] = []

    def execve(path: str, command: list[str], env: dict[str, str]) -> None:
        calls.append((path, command, env))

    monkeypatch.setenv("ZENITY_CANCEL", "42")
    monkeypatch.setattr(native.os, "execve", execve)

    def replace_which(_: object) -> str:
        return "/usr/bin/zenity"

    monkeypatch.setattr(native.shutil, "which", replace_which)
    hint = str(tmp_path.resolve())
    assert run_helper(monkeypatch, "linux", hint) == 0
    assert calls[0][0] == "/usr/bin/zenity"
    assert f"--filename={hint}/" in calls[0][1]
    assert "ZENITY_CANCEL" not in calls[0][2]

    def replace_which_2(tool: str) -> str | None:
        return "/usr/bin/kdialog" if tool == "kdialog" else None

    monkeypatch.setattr(
        native.shutil,
        "which",
        replace_which_2,
    )
    assert run_helper(monkeypatch, "linux", hint) == 0
    assert calls[1][0] == "/usr/bin/kdialog"
    assert calls[1][1][-2:] == ["--getexistingdirectory", hint]


def test_macos_passes_the_hint_as_data(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    directory = tmp_path / "quotes ' and spaces"
    directory.mkdir()
    hint = str(directory.resolve())
    calls: list[tuple[str, list[str]]] = []

    def execv(path: str, command: list[str]) -> None:
        calls.append((path, command))

    monkeypatch.setattr(native.os, "execv", execv)
    assert run_helper(monkeypatch, "darwin", hint) == 0
    assert calls[0][0] == "/usr/bin/osascript"
    assert calls[0][1][-1] == hint
    assert hint not in calls[0][1][-2]


@pytest.mark.parametrize("failure", ["missing_tool", "exec_error"])
def test_helper_setup_failure_cannot_be_mistaken_for_cancel(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failure: str
) -> None:

    def replace_which(_: object) -> str | None:
        return None if failure == "missing_tool" else "/missing/zenity"

    monkeypatch.setattr(
        native.shutil,
        "which",
        replace_which,
    )

    def fail(*args: object) -> Never:
        raise FileNotFoundError("Native executable disappeared")

    monkeypatch.setattr(native.os, "execve", fail)
    assert run_helper(monkeypatch, "linux") == 2
    captured = capsys.readouterr()
    if failure == "missing_tool":
        assert "No desktop folder picker" in captured.err
    else:
        assert "Native executable disappeared" in captured.err
    with pytest.raises(RuntimeError):
        _ = native.decode_result(
            captured.out.encode(), captured.err.encode(), 2, platform="linux"
        )


@pytest.mark.parametrize("selection", ["", "C:/Projects/café"])
def test_windows_destroys_hidden_parent_after_selection(
    monkeypatch: pytest.MonkeyPatch, selection: str, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = []
    monkeypatch.setattr(native, "enable_dpi_awareness", lambda: calls.append("scaling"))

    def callback(*_args: object) -> None:
        return None

    root = SimpleNamespace(
        withdraw=lambda: calls.append("hidden"),
        attributes=callback,
        destroy=lambda: calls.append("destroyed"),
    )

    def create_parent() -> SimpleNamespace:
        calls.append("created")
        return root

    def callback_2(**_kwargs: object) -> str:
        return selection

    module = SimpleNamespace(
        Tk=create_parent,
        filedialog=SimpleNamespace(askdirectory=callback_2),
    )
    monkeypatch.setitem(native.sys.modules, "tkinter", module)
    assert run_helper(monkeypatch, "win32") == 0
    result = capsys.readouterr()
    assert native.decode_result(
        result.out.encode(), result.err.encode(), 0, platform="win32"
    ) == (selection if selection != "" else None)
    assert calls == ["scaling", "created", "hidden", "destroyed"]


def test_folder_hint_is_optional_and_checked_in_helper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands: list[list[str]] = []

    def execv(path: str, command: list[str]) -> None:
        commands.append(command)

    monkeypatch.setattr(native.os, "execv", execv)
    for hint in (str(tmp_path), str(tmp_path / "missing"), "\0", ""):
        assert run_helper(monkeypatch, "darwin", hint) == 0
    assert [command[-1] for command in commands] == [
        str(tmp_path.resolve()),
        "",
        "",
        "",
    ]
