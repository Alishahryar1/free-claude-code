"""Convert Anthropic Messages into an upstream OpenAI Responses request."""

import json
from collections.abc import Mapping

from free_claude_code.core.anthropic.content import get_block_attr
from free_claude_code.core.anthropic.conversion import (
    resolve_anthropic_tool_choice,
    unrepresentable_client_tool_constraints,
)
from free_claude_code.core.anthropic.image_sources import (
    AnthropicImageSourceError,
    portable_anthropic_image_url,
)
from free_claude_code.core.anthropic.models import (
    ContentBlockImage,
    MessageContentBlock,
    MessagesRequest,
)
from free_claude_code.core.anthropic.request_serialization import (
    is_noop_context_management,
    serialize_tool_result_content,
)
from free_claude_code.core.anthropic.tool_results import (
    ToolResultText,
    decompose_tool_result_content,
)
from free_claude_code.core.history_replay import (
    HistoryReplayError,
    has_readable_replay,
    is_replay,
    readable_reasoning,
    tool_history_context,
    unprotected_replay,
    validate_hosted_tool_history,
)
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_tool_names import OpenAIToolNameCodec
from free_claude_code.core.reasoning import ReasoningPolicy
from free_claude_code.core.tool_schema_patterns import translate_tool_schema_patterns

from .errors import ResponsesConversionError
from .ids import new_reasoning_item_id
from .reasoning import responses_reasoning_config


def build_responses_provider_request(
    request: MessagesRequest,
    *,
    reasoning: ReasoningPolicy,
) -> JsonObject:
    """Build a stateless Responses request without silently dropping fields."""

    _validate_supported_request(request)
    tool_names = OpenAIToolNameCodec.from_request(request)
    instructions = _system_text(request)
    input_items: list[JsonObject] = []
    for message in request.messages:
        if message.role == "assistant":
            input_items.extend(
                _assistant_items(
                    message.content,
                    reasoning_content=message.reasoning_content,
                    tool_names=tool_names,
                )
            )
        else:
            input_items.extend(_user_items(message.content))

    if len(input_items) == 0:
        raise ResponsesConversionError(
            "OpenAI Responses conversion requires at least one user or assistant item."
        )

    body: JsonObject = {
        "model": request.model,
        "input": input_items,
        "stream": True,
        "store": False,
        "include": ["reasoning.encrypted_content"],
    }
    if len(instructions) > 0:
        body["instructions"] = "\n\n".join(instructions)
    if request.max_tokens is not None:
        body["max_output_tokens"] = request.max_tokens
    if request.temperature is not None:
        body["temperature"] = request.temperature
    if request.top_p is not None:
        body["top_p"] = request.top_p
    if request.metadata is not None:
        body["metadata"] = request.metadata
    if len(request.listed_tools) > 0:
        body["tools"] = [
            {
                "type": "function",
                "name": tool_names.encode(tool.name),
                "description": tool.description,
                "parameters": translate_tool_schema_patterns(
                    tool.input_schema
                    if tool.input_schema is not None and len(tool.input_schema) > 0
                    else {"type": "object", "properties": {}}
                ),
                "strict": False,
            }
            for tool in request.listed_tools
        ]
    tool_choice = resolve_anthropic_tool_choice(request.tools, request.tool_choice)
    if tool_choice is not None:
        body["tool_choice"] = _tool_choice(tool_choice, tool_names=tool_names)
        if tool_choice.get("disable_parallel_tool_use") is True:
            body["parallel_tool_calls"] = False
    if len(reasoning_config := responses_reasoning_config(reasoning)) > 0:
        body["reasoning"] = reasoning_config
    return body


def _validate_supported_request(request: MessagesRequest) -> None:
    if request.model_extra is not None and len(request.model_extra) > 0:
        raise ResponsesConversionError(
            "OpenAI Responses does not support these request fields: "
            f"{sorted(request.model_extra)}."
        )
    provider_tool_types = sorted(
        {
            tool.type
            for tool in request.listed_tools
            if tool.type is not None
            and (tool.type != "custom" or tool.input_schema is None)
        }
    )
    if len(provider_tool_types) > 0:
        raise ResponsesConversionError(
            "OpenAI Responses cannot represent provider-managed tool types: "
            f"{provider_tool_types}."
        )
    for tool in request.listed_tools:
        if tool.type == "custom" and (
            len(constraints := unrepresentable_client_tool_constraints(tool)) > 0
        ):
            raise ResponsesConversionError(
                f"OpenAI Responses cannot enforce {constraints} for tool {tool.name!r}."
            )
    unsupported: list[str] = []
    if request.stop_sequences is not None and len(request.stop_sequences) > 0:
        unsupported.append("stop_sequences")
    if request.top_k is not None:
        unsupported.append("top_k")
    if not is_noop_context_management(request.context_management):
        unsupported.append("context_management")
    unsupported.extend(_unsupported_output_config_paths(request.output_config))
    if request.mcp_servers is not None and len(request.mcp_servers) > 0:
        unsupported.append("mcp_servers")
    if request.extra_body is not None and len(request.extra_body) > 0:
        unsupported.append("extra_body")
    if len(unsupported) > 0:
        raise ResponsesConversionError(
            "OpenAI Responses cannot represent these fields without data loss: "
            f"{unsupported}."
        )


def _unsupported_output_config_paths(
    output_config: Mapping[str, object] | None,
) -> list[str]:
    if output_config is None or len(output_config) == 0:
        return []
    return [f"output_config.{key}" for key in sorted(output_config) if key != "effort"]


def _system_text(request: MessagesRequest) -> list[str]:
    if request.system is None:
        return []
    if isinstance(request.system, str):
        return [request.system] if request.system != "" else []
    return [part.text for part in request.system if part.text != ""]


def _assistant_items(
    content: str | list[MessageContentBlock],
    *,
    reasoning_content: str | None,
    tool_names: OpenAIToolNameCodec,
) -> list[JsonObject]:
    text_parts: list[JsonObject] = []
    if isinstance(content, str):
        text_parts.append({"type": "output_text", "text": content})
        blocks: list[MessageContentBlock] = []
    else:
        blocks = content
    try:
        validate_hosted_tool_history(
            [
                {
                    "type": block.type,
                    "id": get_block_attr(block, "id", None),
                    "tool_use_id": get_block_attr(block, "tool_use_id", None),
                }
                for block in blocks
            ]
        )
    except HistoryReplayError as error:
        raise ResponsesConversionError(str(error)) from error
    items: list[JsonObject] = []

    def flush_text() -> None:
        if len(text_parts) > 0:
            items.append(_assistant_message(list(text_parts)))
            text_parts.clear()

    if reasoning_content is not None and not any(
        block.type == "thinking" for block in blocks
    ):
        items.append(
            {
                "id": new_reasoning_item_id(),
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": reasoning_content}],
                "summary": [],
            }
        )
    for block in blocks:
        if block.type == "text":
            text_parts.append({"type": "output_text", "text": block.text})
            continue
        flush_text()
        carrier = (
            block.signature
            if block.type == "thinking"
            else block.data
            if block.type == "redacted_thinking"
            else None
        )
        if (record := unprotected_replay(carrier)) is not None:
            items.append(
                {
                    "id": new_reasoning_item_id(),
                    "type": "reasoning",
                    "summary": [],
                    "content": [
                        {"type": "reasoning_text", "text": text}
                        for text, _ in readable_reasoning(record.native)
                    ],
                }
            )
            continue
        if block.type == "thinking":
            signature = block.signature
            item: JsonObject = {
                "id": new_reasoning_item_id(),
                "type": "reasoning",
                "summary": [],
            }
            if signature is not None and signature != "":
                item["encrypted_content"] = signature
                if not is_replay(signature):
                    items.append(item)
                    thinking = block.thinking
                    if thinking != "":
                        items.append(
                            _assistant_message(
                                [{"type": "output_text", "text": thinking}]
                            )
                        )
                    continue
            if signature in (None, "") or not has_readable_replay(signature):
                item["content"] = [
                    {
                        "type": "reasoning_text",
                        "text": block.thinking,
                    }
                ]
            items.append(item)
        elif block.type == "redacted_thinking":
            items.append(
                {
                    "id": new_reasoning_item_id(),
                    "type": "reasoning",
                    "summary": [],
                    "encrypted_content": block.data,
                }
            )
        elif block.type == "tool_use":
            items.append(
                {
                    "type": "function_call",
                    "call_id": block.id,
                    "name": tool_names.encode(block.name),
                    "arguments": json.dumps(
                        block.input,
                        ensure_ascii=False,
                        separators=(",", ":"),
                    ),
                }
            )
        elif block.type in {
            "server_tool_use",
            "web_search_tool_result",
            "web_fetch_tool_result",
        }:
            native = block.model_dump(mode="json", exclude_none=True)
            items.append(
                _assistant_message(
                    [{"type": "output_text", "text": tool_history_context(native)}]
                )
            )
        else:
            raise ResponsesConversionError(
                f"OpenAI Responses cannot represent assistant content block {block.type!r}."
            )
    flush_text()
    return items


def _user_items(content: str | list[MessageContentBlock]) -> list[JsonObject]:
    if isinstance(content, str):
        return [_user_message([{"type": "input_text", "text": content}])]

    items: list[JsonObject] = []
    message_parts: list[JsonObject] = []

    def flush_message() -> None:
        if len(message_parts) > 0:
            items.append(_user_message(list(message_parts)))
            message_parts.clear()

    for block in content:
        if block.type == "text":
            message_parts.append(
                {
                    "type": "input_text",
                    "text": block.text,
                }
            )
        elif block.type == "image":
            message_parts.append(_image_part(block))
        elif block.type == "tool_result":
            flush_message()
            tool_content = block.content
            try:
                decomposed = decompose_tool_result_content(tool_content)
            except AnthropicImageSourceError as exc:
                raise ResponsesConversionError(str(exc)) from exc
            if decomposed.has_images:
                image_output: list[JsonObject] = []
                for part in decomposed.parts:
                    if isinstance(part, ToolResultText):
                        image_output.append({"type": "input_text", "text": part.text})
                    else:
                        image_output.append(
                            {"type": "input_image", "image_url": part.url}
                        )
                output = image_output
            else:
                output = serialize_tool_result_content(tool_content)
            items.append(
                {
                    "type": "function_call_output",
                    "call_id": block.tool_use_id,
                    "output": output,
                }
            )
        elif block.type == "document":
            raise ResponsesConversionError(
                "OpenAI Responses provider does not support Anthropic document blocks."
            )
        else:
            raise ResponsesConversionError(
                f"OpenAI Responses cannot represent user content block {block.type!r}."
            )
    flush_message()
    return items


def _image_part(block: ContentBlockImage) -> JsonObject:
    try:
        url = portable_anthropic_image_url(block.source)
    except AnthropicImageSourceError as exc:
        raise ResponsesConversionError(str(exc)) from exc
    return {"type": "input_image", "image_url": url}


def _assistant_message(content: list[JsonObject]) -> JsonObject:
    return {"type": "message", "role": "assistant", "content": content}


def _user_message(content: list[JsonObject]) -> JsonObject:
    return {"type": "message", "role": "user", "content": content}


def _tool_choice(
    choice: JsonObject,
    *,
    tool_names: OpenAIToolNameCodec,
) -> str | dict[str, str]:
    choice_type: object = choice.get("type")
    if choice_type in ("auto", "none"):
        return str(choice_type)
    if choice_type == "any":
        return "required"
    if choice_type == "tool":
        name = choice.get("name")
        if not isinstance(name, str) or name == "":
            raise ResponsesConversionError("Forced tool choice requires a tool name.")
        return {"type": "function", "name": tool_names.encode(name)}
    raise ResponsesConversionError(f"Unsupported tool_choice type {choice_type!r}.")
