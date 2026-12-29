"""Locate the bash that runs workflow scripts in tests."""

import shutil
import sys
from pathlib import Path


def find_bash() -> str | None:
    """Return a bash that inherits the environment, never WSL's on Windows."""
    if sys.platform != "win32":
        return shutil.which("bash")
    git = shutil.which("git")
    if git is None:
        return None
    # git.exe is in Git/cmd or Git/mingw64/bin, depending on the calling shell.
    for parent in Path(git).resolve().parents:
        bash = parent / "bin" / "bash.exe"
        if bash.is_file():
            return str(bash)
    return None
