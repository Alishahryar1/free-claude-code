"""Run the same native launcher entry points across the CLI contract tests."""

from collections.abc import Callable

import pytest

from free_claude_code.cli.launchers import (
    agy,
    aider,
    atomcode,
    claude,
    cline,
    codex,
    dsh,
    grok,
    hermes,
    muse,
    opencode,
    pi,
)

LAUNCHERS: dict[str, Callable[[list[str]], None]] = {
    "claude": claude.launch,
    "codex": codex.launch,
    "pi": pi.launch,
    "opencode": opencode.launch,
    "cline": cline.launch,
    "hermes": hermes.launch,
    "dsh": dsh.launch,
    "grok": grok.launch,
    "muse": muse.launch,
    "agy": agy.launch,
    "aider": aider.launch,
    "atomcode": atomcode.launch,
}


def launch(name: str, args: list[str], exit_code: int = 23) -> None:
    with pytest.raises(SystemExit) as exc:
        LAUNCHERS[name](args)
    assert exc.value.code == exit_code
