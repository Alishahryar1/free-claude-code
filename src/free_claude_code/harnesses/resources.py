"""Private native configuration owned by one launcher process lifetime."""

import json
import os
import shutil
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

from free_claude_code.config.paths import launcher_temp_dir_path
from free_claude_code.core.json_types import JsonValue

# Detached children can keep reading their launch files after the launcher returns. Prune old
# retained directories on later launches instead of deleting them immediately with the ExitStack.
_STALE_LAUNCH_DIRECTORY_AGE_SECONDS = 7 * 24 * 60 * 60
_RETAINED_MARKER_NAME = ".retained"


class LaunchResources:
    """Lazily allocate files and register cleanup with the shared launch scope."""

    def __init__(self, stack: ExitStack) -> None:
        self._stack = stack
        self._directory: Path | None = None
        self._retain_directory = False

    @property
    def directory(self) -> Path:
        if self._directory is None:
            base = launcher_temp_dir_path()
            base.mkdir(parents=True, mode=0o700, exist_ok=True)
            if os.name != "nt":
                base.chmod(0o700)
            _prune_stale_directories(base)
            directory = Path(tempfile.mkdtemp(prefix="fcc-", dir=base))
            if os.name != "nt":
                directory.chmod(0o700)
            self._directory = directory
            _ = self._stack.callback(self._cleanup_directory, directory)
        return self._directory

    def retain(self) -> None:
        """Keep the directory after this launch scope exits for a detached child process."""

        if self._directory is None:
            return
        try:
            (self._directory / _RETAINED_MARKER_NAME).touch(exist_ok=True)
        except OSError:
            return
        self._retain_directory = True

    def _cleanup_directory(self, directory: Path) -> None:
        if not self._retain_directory:
            shutil.rmtree(directory, ignore_errors=True)

    def write_json(self, filename: str, payload: JsonValue) -> Path:
        """Write JSON, also accepted by native YAML readers, without overwrites."""

        path = self.directory / filename
        path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
        descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump(payload, output, ensure_ascii=True, indent=2)
            _ = output.write("\n")
        return path


def _prune_stale_directories(base: Path) -> None:
    cutoff = time.time() - _STALE_LAUNCH_DIRECTORY_AGE_SECONDS
    for path in base.iterdir():
        try:
            if (
                path.is_dir()
                and not path.is_symlink()
                and (path / _RETAINED_MARKER_NAME).is_file()
                and path.stat().st_mtime < cutoff
            ):
                shutil.rmtree(path, ignore_errors=True)
        except OSError:
            continue
