"""Task/subagent display state for messaging transcripts."""

from loguru import logger

from free_claude_code.core.json_types import is_wire_dict
from free_claude_code.core.text import display_text

from .segments import SubagentSegment


class SubagentState:
    """Track active Task tool calls that suppress nested text/thinking output."""

    def __init__(self, *, debug: bool = False) -> None:
        self._stack: list[str] = []
        self._segments: list[SubagentSegment] = []
        self._debug = debug

    @property
    def open_ids(self) -> tuple[str, ...]:
        return tuple(self._stack)

    def in_subagent(self) -> bool:
        return bool(self._stack)

    def current_segment(self) -> SubagentSegment | None:
        return self._segments[-1] if len(self._segments) > 0 else None

    def push(self, tool_id: str, segment: SubagentSegment) -> None:
        marker = tool_id.strip()
        if marker == "":
            marker = f"__task_{len(self._stack) + 1}"
        self._stack.append(marker)
        self._segments.append(segment)
        if self._debug:
            logger.debug(
                "SUBAGENT_STACK: push id=%r depth=%d heading=%r",
                marker,
                len(self._stack),
                segment.description,
            )

    def close_for_tool_result(self, tool_id: str, *, tool_name: str | None) -> None:
        if len(self._stack) == 0:
            return
        tool_id = tool_id.strip()
        top = len(self._stack) - 1
        if tool_id != "":
            for idx in range(top, -1, -1):
                if _ids_roughly_match(self._stack[idx], tool_id):
                    self._pop_to_depth(
                        idx, tool_id, "LIFO" if idx == top else "matched"
                    )
                    return
            if tool_name not in (None, "Task") or "task" not in tool_id.lower():
                return

        if self._stack[top].startswith("__task_"):
            self._pop_to_depth(top, self._stack[top], "synthetic")

    def _pop_to_depth(self, idx: int, requested_id: str, reason: str) -> None:
        while len(self._stack) > idx:
            popped = self._stack.pop()
            if len(self._segments) > 0:
                _ = self._segments.pop()
            if self._debug:
                logger.debug(
                    "SUBAGENT_STACK: pop id=%r depth=%d (%s=%r)",
                    popped,
                    len(self._stack),
                    reason,
                    requested_id,
                )


def task_heading_from_input(input_value: object) -> str:
    if is_wire_dict(input_value):
        for key in ("description", "subagent_type", "type"):
            value = display_text(input_value.get(key)).strip()
            if value != "":
                return value
    return "Subagent"


def _ids_roughly_match(stack_id: str, result_id: str) -> bool:
    if stack_id == "" or result_id == "":
        return False
    return (
        stack_id == result_id
        or stack_id.startswith(result_id)
        or result_id.startswith(stack_id)
    )
