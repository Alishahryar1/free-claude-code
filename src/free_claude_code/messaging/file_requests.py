"""Agent-initiated file delivery requests.

The agent runs in a subprocess and cannot upload attachments itself, so it
asks for a file to be delivered by printing a marker line on its own line::

    [fcc:send-file] /home/user/Documents/report.pdf

The marker is stripped from the chat transcript and never rendered, and the
requested path is then delivered through the same root/size checks as
``/send``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MARKER = "[fcc:send-file]"

# The marker must start a line and stand alone before the path, so prose that
# merely mentions it is not executed.
_REQUEST_RE = re.compile(
    r"(?m)^[ \t]*" + re.escape(MARKER) + r"[ \t]+(`[^`\n]+`|\S[^\n]*)$"
)
# A complete marker line: a path terminated by a newline. Used to detect a
# marker whose path has not fully streamed in yet.
_MARKER_LINE_RE = re.compile(r"^[ \t]*" + re.escape(MARKER) + r"[ \t]+\S[^\n]*\n")
# Matches a marker line plus its newline, so removing it leaves no blank gap.
_DROP_MARKER_LINE_RE = re.compile(
    r"(?m)^[ \t]*" + re.escape(MARKER) + r"[ \t]+(`[^`\n]+`|\S[^\n]*)\n?"
)
_TRAILING_MARKUP = "`'\""


@dataclass(frozen=True, slots=True)
class ExtractedFileRequests:
    """Text with delivery markers removed and the paths they requested."""

    text: str
    paths: tuple[str, ...]


def extract_file_requests(text: str) -> ExtractedFileRequests:
    """Remove file-delivery markers from ``text`` and collect their paths."""
    paths: list[str] = []

    def _take(match: re.Match[str]) -> str:
        path = _clean_path(match.group(1))
        if path:
            paths.append(path)
        return ""

    cleaned = _DROP_MARKER_LINE_RE.sub(_take, text)
    # Drop blank lines the removed markers leave behind.
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return ExtractedFileRequests(text=cleaned, paths=tuple(paths))


def split_incomplete_marker(text: str) -> tuple[str, str]:
    """Split ``text`` into renderable input and an unfinished marker line.

    Streamed text can end partway through a marker (``[fcc:send``) or after a
    complete marker whose path line has not been terminated yet. That tail is
    held back so it is neither rendered nor dropped.
    """
    cut = _partial_marker_suffix(text)
    if cut:
        return text[: len(text) - cut], text[len(text) - cut :]
    index = text.rfind(MARKER)
    if index < 0:
        return text, ""
    head, tail = text[:index], text[index:]
    if _MARKER_LINE_RE.match(tail):
        return text, ""
    # The marker may not start its own line; only the line prefix counts.
    line_start = head.rfind("\n") + 1
    if head[line_start:].strip():
        return text, ""
    return head, tail


def _partial_marker_suffix(text: str) -> int:
    """Return how many trailing chars start an incomplete ``MARKER``."""
    for size in range(min(len(MARKER) - 1, len(text)), 0, -1):
        if text.endswith(MARKER[:size]):
            return size
    return 0


def _clean_path(raw: str) -> str:
    path = raw.strip()
    if len(path) >= 2 and path.startswith("`") and path.endswith("`"):
        path = path[1:-1]
    return path.strip().strip(_TRAILING_MARKUP).strip()


def agent_instructions(roots: list[str], max_mb: float) -> str:
    """Return the chat-only file delivery instructions for the agent prompt."""
    allowed = ", ".join(roots) if roots else "(none configured)"
    return (
        "FILE DELIVERY: you cannot upload attachments to the chat yourself. "
        "Links such as file:///… do not work for the user. When the user asks "
        "you to send them a file, print this marker on a line by itself:\n"
        f"{MARKER} /absolute/path/to/file\n"
        "The chat client then uploads that file as an attachment. Use it only "
        "for files the user asked you to send. Allowed directories: "
        f"{allowed}. Largest file: {max_mb:g} MB."
    )


__all__ = [
    "MARKER",
    "ExtractedFileRequests",
    "agent_instructions",
    "extract_file_requests",
    "split_incomplete_marker",
]
