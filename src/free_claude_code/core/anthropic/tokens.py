"""Token estimation for Anthropic-compatible requests."""

import json
from collections.abc import Callable, Sequence

from loguru import logger

from free_claude_code.core.json_types import is_wire_dict, is_wire_list
from free_claude_code.core.text import text_or
from free_claude_code.core.token_estimation import (
    estimate_image_tokens,
    estimate_text_tokens,
)

from .content import get_block_attr, get_block_type
from .models import Message, NativeTokenCountMessage, SystemContent, Tool

type CountMessages = Sequence[Message | NativeTokenCountMessage]
type CountSystem = str | Sequence[SystemContent | dict[str, object]] | None
type CountTools = Sequence[Tool | dict[str, object]] | None
type TokenCounter = Callable[[CountMessages, CountSystem, CountTools], int]


def _image_tokens(block: object) -> int:
    """Estimate one image block from its base64 size, or a flat cost without data.

    Tool-result content is not validated, so ``data`` can be any JSON value there;
    only a string has a meaningful size, anything else gets the flat cost.
    """
    source = get_block_attr(block, "source")
    if is_wire_dict(source):
        data = source.get("data")
        if not bool(data):
            data = source.get("base64")
        if isinstance(data, str) and data != "":
            return estimate_image_tokens(len(data))
    return estimate_image_tokens()


def get_token_count(
    messages: CountMessages,
    system: CountSystem = None,
    tools: CountTools = None,
) -> int:
    """Estimate token count for a request."""
    total_tokens = 0

    if system is not None and len(system) > 0:
        if isinstance(system, str):
            total_tokens += estimate_text_tokens(system)
        else:
            for block in system:
                if isinstance(block, dict) and block.get("type") != "text":
                    total_tokens += estimate_text_tokens(
                        json.dumps(block, ensure_ascii=False)
                    )
                else:
                    text = get_block_attr(block, "text", "")
                    if bool(text):
                        total_tokens += estimate_text_tokens(str(text))
        total_tokens += 4

    for msg in messages:
        if isinstance(msg.content, str):
            total_tokens += estimate_text_tokens(msg.content)
        elif isinstance(msg.content, list):
            for block in msg.content:
                b_type = get_block_attr(block, "type")

                if b_type == "text":
                    text = get_block_attr(block, "text", "")
                    total_tokens += estimate_text_tokens(str(text))
                elif b_type == "thinking":
                    thinking = get_block_attr(block, "thinking", "")
                    total_tokens += estimate_text_tokens(str(thinking))
                elif b_type == "tool_use":
                    name = get_block_attr(block, "name", "")
                    inp = get_block_attr(block, "input", {})
                    block_id = get_block_attr(block, "id", "")
                    total_tokens += estimate_text_tokens(str(name))
                    total_tokens += estimate_text_tokens(
                        json.dumps(inp, ensure_ascii=False)
                    )
                    total_tokens += estimate_text_tokens(str(block_id))
                    total_tokens += 15
                elif b_type == "image":
                    total_tokens += _image_tokens(block)
                elif b_type == "tool_result":
                    content = get_block_attr(block, "content", "")
                    tool_use_id = get_block_attr(block, "tool_use_id", "")
                    if isinstance(content, str):
                        total_tokens += estimate_text_tokens(content)
                    elif is_wire_list(content):
                        # Images returned by a tool (Read on an image, MCP screenshots)
                        # are priced like top-level images; serializing them would
                        # count their base64 payload as text.
                        images = [p for p in content if get_block_type(p) == "image"]
                        others = [p for p in content if get_block_type(p) != "image"]
                        total_tokens += sum(_image_tokens(image) for image in images)
                        if len(others) > 0 or len(images) == 0:
                            total_tokens += estimate_text_tokens(
                                json.dumps(others, ensure_ascii=False)
                            )
                    else:
                        total_tokens += estimate_text_tokens(
                            json.dumps(content, ensure_ascii=False)
                        )
                    total_tokens += estimate_text_tokens(str(tool_use_id))
                    total_tokens += 8
                elif b_type in (
                    "server_tool_use",
                    "web_search_tool_result",
                    "web_fetch_tool_result",
                ):
                    dump = getattr(block, "model_dump", None)
                    blob: object = dump() if callable(dump) else block
                    try:
                        total_tokens += estimate_text_tokens(
                            json.dumps(blob, default=str, ensure_ascii=False)
                        )
                    except (TypeError, ValueError, OverflowError) as e:
                        logger.debug(
                            "Block encode fallback b_type={} err={}", b_type, e
                        )
                        total_tokens += estimate_text_tokens(str(blob))
                    total_tokens += 12
                else:
                    logger.debug(
                        "Unexpected block type %r, falling back to json/str encoding",
                        b_type,
                    )
                    try:
                        total_tokens += estimate_text_tokens(
                            json.dumps(block, ensure_ascii=False)
                        )
                    except TypeError, ValueError:
                        total_tokens += estimate_text_tokens(str(block))

    if tools is not None and len(tools) > 0:
        for tool in tools:
            tool_str = (
                json.dumps(tool, ensure_ascii=False)
                if isinstance(tool, dict)
                else tool.name
                + text_or(tool.description, "")
                + json.dumps(tool.input_schema, ensure_ascii=False)
            )
            total_tokens += estimate_text_tokens(tool_str)

    total_tokens += len(messages) * 4
    if tools is not None and len(tools) > 0:
        total_tokens += len(tools) * 5

    return max(1, total_tokens)
