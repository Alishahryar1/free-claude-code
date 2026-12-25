"""DeepSeek Anthropic-to-OpenAI chat request policy."""

from collections.abc import Mapping

from loguru import logger

from free_claude_code.application.errors import InvalidRequestError
from free_claude_code.config.constants import ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS
from free_claude_code.core.anthropic import (
    ReasoningReplayMode,
    dump_messages_request,
)
from free_claude_code.core.anthropic.models import MessagesRequest
from free_claude_code.core.json_types import (
    JsonObject,
    JsonValue,
    json_array,
    json_objects,
)
from free_claude_code.core.reasoning import (
    ReasoningControl,
    ReasoningEffort,
    ReasoningPolicy,
)
from free_claude_code.providers.openai_chat import (
    OpenAIChatRequestPolicy,
    build_openai_chat_request_body,
)

DEEPSEEK_REQUEST_POLICY = OpenAIChatRequestPolicy(
    provider_name="DEEPSEEK",
    reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
    include_extra_body=True,
)

_OMITTED_DOCUMENT_TEXT = (
    "[attachment omitted: DeepSeek does not support document inputs]"
)
_OMITTED_DOCUMENT_BLOCK = {"type": "text", "text": _OMITTED_DOCUMENT_TEXT}


def build_deepseek_request_body(
    request_data: MessagesRequest, *, reasoning: ReasoningPolicy
) -> JsonObject:
    """Build a DeepSeek Chat Completions body from an Anthropic request."""
    logger.debug(
        "DEEPSEEK_REQUEST: chat build model={} msgs={}",
        request_data.model,
        len(request_data.messages),
    )

    data = dump_messages_request(request_data)
    if "messages" in data:
        data["messages"] = _strip_document_blocks(data["messages"])
    _validate_deepseek_request_dict(data)

    sanitized_request = MessagesRequest.model_validate(data)
    body = build_openai_chat_request_body(
        sanitized_request,
        reasoning=reasoning,
        policy=DEEPSEEK_REQUEST_POLICY,
        postprocessors=(
            lambda body, _request, _policy: finalize_deepseek_chat_body(
                body, reasoning
            ),
        ),
    )

    logger.debug(
        "DEEPSEEK_REQUEST: build done model={} msgs={} tools={}",
        body.get("model"),
        len(json_array(body.get("messages", []))),
        len(json_array(body.get("tools", []))),
    )
    return body


def finalize_deepseek_chat_body(body: JsonObject, reasoning: ReasoningPolicy) -> None:
    """Apply source-independent DeepSeek policy to one Chat body."""
    if bool(body.get("tools")) and reasoning.control is not ReasoningControl.OFF:
        for message in json_objects(body.get("messages", [])):
            if (
                message.get("role") == "assistant"
                and message.get("reasoning_content") is None
            ):
                reasoning_text = message.get("reasoning")
                message["reasoning_content"] = (
                    reasoning_text if bool(reasoning_text) else ""
                )

    _downgrade_chat_forced_tool_choice(body)
    _apply_deepseek_chat_extras(body, reasoning)
    if body.get("max_tokens") is None:
        body["max_tokens"] = ANTHROPIC_DEFAULT_MAX_OUTPUT_TOKENS


def _downgrade_chat_forced_tool_choice(body: JsonObject) -> None:
    tool_choice = body.get("tool_choice")
    if not isinstance(tool_choice, dict) or tool_choice.get("type") != "function":
        return
    function = tool_choice.get("function")
    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
        return
    logger.debug(
        "DEEPSEEK_REQUEST: downgrading forced tool_choice to auto for unsupported "
        "native request shape tool={}",
        function["name"],
    )
    body["tool_choice"] = "auto"


def _strip_document_blocks(messages: JsonValue) -> JsonValue:
    if not isinstance(messages, list):
        return messages

    stripped: list[JsonValue] = []
    top_level_dropped: dict[str, int] = {}
    nested_dropped: dict[str, int] = {}
    placeholder_replacements = 0

    for message in messages:
        if not isinstance(message, dict):
            stripped.append(message)
            continue
        content = message.get("content")
        if not isinstance(content, list):
            stripped.append(message)
            continue

        new_content: list[JsonValue] = []
        message_dropped_document = False
        for block in content:
            if isinstance(block, dict):
                btype = block.get("type")
                if btype == "document":
                    top_level_dropped[btype] = top_level_dropped.get(btype, 0) + 1
                    message_dropped_document = True
                    continue
                if btype == "tool_result":
                    inner = block.get("content")
                    if isinstance(inner, list):
                        filtered_inner: list[JsonValue] = []
                        for sub in inner:
                            if isinstance(sub, dict) and sub.get("type") == "document":
                                sub_type = "document"
                                nested_dropped[sub_type] = (
                                    nested_dropped.get(sub_type, 0) + 1
                                )
                                continue
                            filtered_inner.append(sub)
                        if len(filtered_inner) == 0:
                            filtered_inner = [_OMITTED_DOCUMENT_BLOCK]
                            placeholder_replacements += 1
                        new_block = dict(block)
                        new_block["content"] = filtered_inner
                        new_content.append(new_block)
                        continue
            new_content.append(block)
        if len(new_content) == 0 and message_dropped_document:
            new_content = [_OMITTED_DOCUMENT_BLOCK]
            placeholder_replacements += 1
        new_msg = dict(message)
        new_msg["content"] = new_content
        stripped.append(new_msg)

    if len(top_level_dropped) > 0 or len(nested_dropped) > 0:
        logger.warning(
            "DEEPSEEK_REQUEST: stripped unsupported document blocks "
            "(top_level={} nested_in_tool_result={} placeholder_tool_results={}). "
            "The model will not see the omitted document content.",
            dict(top_level_dropped),
            dict(nested_dropped),
            placeholder_replacements,
        )
    return stripped


def _is_server_listed_tool(tool: Mapping[str, JsonValue]) -> bool:
    name = tool.get("name")
    if isinstance(name, str) and name.strip() in ("web_search", "web_fetch"):
        return True
    typ = tool.get("type")
    if isinstance(typ, str):
        return typ.startswith("web_search") or typ.startswith("web_fetch")
    return False


def _walk_block_list_for_unsupported(blocks: JsonValue, *, where: str) -> None:
    if not isinstance(blocks, list):
        return
    for block in blocks:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "document":
            raise InvalidRequestError(
                f"DeepSeek native does not support {btype!r} blocks ({where})."
            )
        if btype == "tool_result" and "content" in block:
            _walk_block_list_for_unsupported(
                block["content"],
                where=f"{where} (tool_result content)",
            )


def _validate_deepseek_request_dict(data: JsonObject) -> None:
    mcp = data.get("mcp_servers")
    if bool(mcp):
        raise InvalidRequestError("DeepSeek does not support mcp_servers on requests.")

    tools = data.get("tools")
    for tool in tools if isinstance(tools, list) else ():
        if not isinstance(tool, dict):
            continue
        if _is_server_listed_tool(tool):
            raise InvalidRequestError(
                "DeepSeek does not support listed Anthropic server tools "
                "(web_search / web_fetch). Remove them or use a different provider."
            )

    messages = data.get("messages")
    for i, message in enumerate(messages if isinstance(messages, list) else ()):
        if not isinstance(message, dict):
            continue
        content = message.get("content")
        if isinstance(content, list):
            _walk_block_list_for_unsupported(
                content,
                where=f"messages[{i}].content",
            )

    system = data.get("system")
    if isinstance(system, list):
        _walk_block_list_for_unsupported(system, where="system")


def _apply_deepseek_chat_extras(body: JsonObject, policy: ReasoningPolicy) -> None:
    extra_body = body.setdefault("extra_body", {})
    if not isinstance(extra_body, dict):
        return
    if policy.control is ReasoningControl.OFF:
        extra_body["thinking"] = {"type": "disabled"}
        return
    if policy.effort in {ReasoningEffort.XHIGH, ReasoningEffort.MAX}:
        body["reasoning_effort"] = "max"
    elif policy.effort is not None:
        body["reasoning_effort"] = "high"
    elif policy.requests_reasoning:
        extra_body["thinking"] = {"type": "enabled"}
