"""Safe host-file resolution for outbound messaging attachments."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass

from loguru import logger

# Discord's default per-file upload limit for bots without server boosts (10 MiB).
DEFAULT_MAX_FILE_BYTES = 10 * 1024 * 1024

_WARNED_ROOTS: set[str] = set()
_WARN_LOCK = threading.Lock()


class FileDeliveryError(Exception):
    """Raised when a requested attachment cannot be safely delivered."""

    def __init__(self, user_message: str) -> None:
        super().__init__(user_message)
        self.user_message = user_message


@dataclass(frozen=True, slots=True)
class ResolvedFile:
    """A host file that has been validated for delivery."""

    path: str
    name: str
    size: int

    def open(self) -> tuple[int, int]:
        """Open the file for reading and return ``(fd, size)``.

        The descriptor is opened before the size is trusted, so a symlink
        swapped in between validation and upload cannot change what is read.
        The caller owns the descriptor and must close it.
        """
        flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_BINARY", 0)
        try:
            fd = os.open(self.path, flags)
        except OSError:
            raise FileDeliveryError("File could not be read.") from None
        try:
            size = os.fstat(fd).st_size
            if size <= 0:
                raise FileDeliveryError("File is empty.")
            if size > self.size:
                raise FileDeliveryError("File changed after it was checked. Try again.")
        except BaseException:
            os.close(fd)
            raise
        return fd, size


def resolve_outbound_file(
    requested: str,
    *,
    roots: Iterable[str],
    max_bytes: int = DEFAULT_MAX_FILE_BYTES,
    is_file: Callable[[str], bool] = os.path.isfile,
) -> ResolvedFile:
    """Resolve ``requested`` to an absolute file inside one of ``roots``.

    Relative paths are resolved against the first root. ``~`` is expanded.
    Symlinks are resolved first so they cannot escape the allowed roots.
    """
    raw = (requested or "").strip().strip("`'\"")
    if not raw:
        raise FileDeliveryError("No path given.")

    root_list = [os.path.realpath(r) for r in roots if r]
    if not root_list:
        raise FileDeliveryError("No allowed directory is configured for file delivery.")

    candidate = os.path.expanduser(raw)
    if not os.path.isabs(candidate):
        candidate = os.path.join(root_list[0], candidate)
    candidate = os.path.realpath(candidate)

    _warn_if_root_covers_filesystem(root_list)

    if not any(_is_within(candidate, root) for root in root_list):
        raise FileDeliveryError("Path is outside the allowed upload roots.")

    if not is_file(candidate):
        raise FileDeliveryError("File not found.")

    try:
        size = os.path.getsize(candidate)
    except OSError:
        raise FileDeliveryError("File could not be read.") from None

    if size <= 0:
        raise FileDeliveryError("File is empty.")
    if size > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        size_mb = size / (1024 * 1024)
        raise FileDeliveryError(
            f"File is too large ({size_mb:.1f} MB, limit {limit_mb:.0f} MB)."
        )

    name = safe_attachment_name(os.path.basename(candidate))
    return ResolvedFile(path=candidate, name=name, size=size)


def safe_attachment_name(name: str) -> str:
    """Return a filename that cannot inject Markdown or path separators."""
    cleaned = "".join(
        ch for ch in name if ch.isprintable() and ch not in "/\\|*`~_\r\n\t"
    ).strip(" .")
    return cleaned[:120] or "file"


def default_file_roots(configured: str | None, fallback: str) -> list[str]:
    """Expand ``MESSAGING_FILE_ROOTS`` into absolute upload roots.

    Empty or missing configuration falls back to ``~`` (the home directory).
    Entries are separated by ``os.pathsep`` and may use ``~``.
    """
    raw = (configured or "").strip() or "~"
    roots: list[str] = []
    for entry in raw.split(os.pathsep):
        entry = entry.strip()
        if not entry:
            continue
        roots.append(os.path.abspath(os.path.expanduser(entry)))
    if not roots:
        roots.append(os.path.abspath(fallback))
    return roots


def _warn_if_root_covers_filesystem(roots: list[str]) -> None:
    """Warn once when an upload root exposes the whole filesystem."""
    for root in roots:
        if root in ("/", os.path.realpath(os.sep)) and root not in _WARNED_ROOTS:
            with _WARN_LOCK:
                _WARNED_ROOTS.add(root)
            logger.warning(
                "MESSAGING_FILE_ROOTS allows '/' - the chat can upload any "
                "world-readable file. Point it at your home directory instead."
            )


def _is_within(path: str, root: str) -> bool:
    if path == root:
        return True
    return path.startswith(root.rstrip(os.sep) + os.sep)


__all__ = [
    "DEFAULT_MAX_FILE_BYTES",
    "FileDeliveryError",
    "ResolvedFile",
    "default_file_roots",
    "resolve_outbound_file",
    "safe_attachment_name",
]
