"""Run an installed entry point by name (used by Windows ``.cmd`` launchers)."""

import os
import sys
from collections.abc import Callable
from importlib.metadata import entry_points
from typing import cast


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(
            "usage: python -m free_claude_code.cli.windows_shim <command> [args...]"
        )
    name, *args = sys.argv[1:]
    # Lets server_command() avoid the App Control-blocked .exe trampoline.
    os.environ["FCC_LAUNCH_SHIM"] = "1"
    for group in ("console_scripts", "gui_scripts"):
        for entry_point in entry_points(group=group, name=name):
            sys.argv = [name, *args]
            cast(Callable[[], None], entry_point.load())()
            return
    raise SystemExit(f"free-claude-code has no command named {name!r}")


if __name__ == "__main__":
    main()
