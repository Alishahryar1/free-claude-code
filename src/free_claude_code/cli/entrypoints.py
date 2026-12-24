"""Lightweight entry points for installed Free Claude Code commands."""

import os
import sys
from collections.abc import Sequence

from free_claude_code.core.version import package_version


def serve(argv: Sequence[str] | None = None) -> None:
    """Attach an interactive terminal to FCC, or own the server when requested."""
    if _print_version_if_requested(argv):
        return

    args = sys.argv[1:] if argv is None else argv
    if "--auto-started" not in args and sys.stdin.isatty() and sys.stdout.isatty():
        from free_claude_code.cli.session_dashboard import serve_session_dashboard

        serve_session_dashboard()
        return

    # Keep the server composition root off metadata-only command paths.
    from free_claude_code.cli.commands import serve as run_server

    if (
        "--auto-started" in args
        and os.environ.get("FCC_SERVER_TERMINAL_DASHBOARD") == "1"
    ):
        run_server(console_logging=False, open_admin_browser=False)
    else:
        run_server(console_logging="--auto-started" not in args)


def _print_version_if_requested(argv: Sequence[str] | None) -> bool:
    args = sys.argv[1:] if argv is None else argv
    if "--version" not in args:
        return False
    print(f"free-claude-code {package_version()}")
    return True


def doctor(argv: Sequence[str] | None = None) -> None:
    """Print and copy a local diagnostic report (registered as ``fcc-doctor``)."""
    if _print_version_if_requested(argv):
        return
    from free_claude_code.cli.doctor import main

    main(argv)
