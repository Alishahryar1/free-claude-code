"""Structured Anthropic tool-result content."""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeGuard

from free_claude_code.core.anthropic.content import get_block_attr, get_block_type
from free_claude_code.core.anthropic.image_sources import (
    portable_anthropic_image_url,
)
from free_claude_code.core.json_types import is_wire_mapping


@dataclass(frozen=True, slots=True)
class ToolResultText:
    text: str


@dataclass(frozen=True, slots=True)
class ToolResultImage:
    url: str


@dataclass(frozen=True, slots=True)
class DecomposedToolResult:
    parts: tuple[ToolResultText | ToolResultImage, ...]
    has_images: bool


def is_document_block(block: object) -> bool:
    """Tool output tagged `document` without a source mapping is plain data."""
    return get_block_type(block) == "document" and is_wire_mapping(
        get_block_attr(block, "source")
    )


def document_text(block: object) -> str:
    """Carry a document as text: inline a text source, name any other one."""
    source = get_block_attr(block, "source")
    if not is_wire_mapping(source):
        return "[document omitted]"
    data = source.get("data")
    if source.get("type") == "text" and isinstance(data, str):
        return data
    for key in ("media_type", "url", "type"):
        label = source.get(key)
        if isinstance(label, str) and label != "":
            return f"[document omitted: {label}]"
    return "[document omitted]"


def _is_block_sequence(content: object) -> TypeGuard[Sequence[object]]:
    return (
        not isinstance(content, (str, Mapping))
        and not hasattr(content, "type")
        and isinstance(content, Sequence)
    )


def decompose_tool_result_content(content: object) -> DecomposedToolResult:
    """Return ordered text/image values for one Anthropic tool result."""
    if content is None:
        blocks: Sequence[object] = ()
    elif _is_block_sequence(content):
        blocks = content
    else:
        blocks = (content,)

    parts: list[ToolResultText | ToolResultImage] = []
    for block in blocks:
        block_type = get_block_type(block)
        if block_type == "text":
            text = get_block_attr(block, "text", "")
            if isinstance(text, str):
                parts.append(ToolResultText(text))
            else:
                parts.append(ToolResultText(str(text)))
        elif block_type == "image":
            source = get_block_attr(block, "source")
            parts.append(ToolResultImage(portable_anthropic_image_url(source)))
        elif is_document_block(block):
            parts.append(ToolResultText(document_text(block)))
        elif isinstance(block, str):
            parts.append(ToolResultText(block))
        elif is_wire_mapping(block):
            parts.append(ToolResultText(json.dumps(dict(block), ensure_ascii=False)))
        else:
            parts.append(ToolResultText(str(block)))

    result = tuple(parts)
    return DecomposedToolResult(
        parts=result,
        has_images=any(isinstance(part, ToolResultImage) for part in result),
    )
