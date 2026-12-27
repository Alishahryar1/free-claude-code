"""Message and tool format converters."""

import json
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

from free_claude_code.core.history_replay import (
    HistoryReplayError,
    has_readable_replay,
    is_replay,
    readable_reasoning,
    reasoning_detail,
    tool_history_context,
    unprotected_replay,
    validate_hosted_tool_history,
)
from free_claude_code.core.json_types import (
    JsonObject,
    JsonValue,
    is_wire_dict,
    is_wire_list,
    json_objects,
    json_text,
)
from free_claude_code.core.openai_chat import (
    IMAGE_TOOL_RESULT_MARKER,
    ChatToolResultImages,
    close_chat_tool_result_turns,
    image_tool_result_label,
)
from free_claude_code.core.text import text_or
from free_claude_code.core.tool_schema_patterns import translate_tool_schema_patterns

from .content import get_block_attr, get_block_type
from .image_sources import AnthropicImageSourceError, portable_anthropic_image_url
from .models import MessagesRequest, Tool
from .request_serialization import serialize_tool_result_content
from .tool_results import (
    ToolResultText,
    decompose_tool_result_content,
    document_text,
)
from .utils import set_if_not_none


class OpenAIConversionError(Exception):
    """Raised when Anthropic content cannot be converted to OpenAI chat without data loss."""


class _MessageInput(Protocol):
    @property
    def role(self) -> str: ...

    @property
    def content(self) -> object: ...


class _ToolInput(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def description(self) -> str | None: ...

    @property
    def input_schema(self) -> JsonObject | None: ...


class ReasoningReplayMode(StrEnum):
    """How assistant reasoning history is replayed to OpenAI-compatible providers."""

    REASONING_CONTENT = "reasoning_content"
    REASONING = "reasoning"


def resolve_anthropic_tool_choice(
    tools: Sequence[object] | None,
    tool_choice: JsonObject | None,
) -> JsonObject | None:
    """Materialize Anthropic's automatic choice when tools are available.

    A choice with no tools has nothing to act on, so it is dropped rather than
    forwarded. Gemini rejects the whole request otherwise, with "Function calling
    config is set without function_declarations".
    """
    if tools is None or len(tools) == 0:
        return None
    if tool_choice is not None:
        return tool_choice
    return {"type": "auto"}


def unrepresentable_client_tool_constraints(tool: Tool) -> list[str]:
    """Identify Anthropic constraints a plain upstream function cannot enforce."""
    options: Mapping[str, object] = (
        tool.model_extra if tool.model_extra is not None else {}
    )
    unsupported = [
        key
        for key in ("strict", "defer_loading")
        if options.get(key) not in (None, False)
    ]
    if options.get("allowed_callers") not in (None, ["direct"]):
        unsupported.append("allowed_callers")
    return unsupported


def _set_replayed_reasoning(
    message: JsonObject, reasoning: str, mode: ReasoningReplayMode
) -> None:
    message[mode.value] = reasoning


def _openai_reject_native_only_top_level_fields(
    request_data: MessagesRequest,
) -> None:
    """OpenAI chat providers may only convert known top-level request fields.

    First-class model fields (e.g. ``context_management``) are not forwarded to
    the OpenAI API but are allowed so clients do not hit spurious 400s.
    Unknown extra keys (``__pydantic_extra__``) are still rejected.
    """
    extra = request_data.model_extra
    if extra is None or len(extra) == 0:
        return
    raise OpenAIConversionError(
        "OpenAI chat conversion does not support these top-level request fields: "
        f"{sorted(extra)}. Remove the unsupported fields."
    )


def _tool_input_schema(tool: _ToolInput) -> JsonObject:
    if tool.input_schema is not None:
        return tool.input_schema
    return {"type": "object", "properties": {}}


def _clean_reasoning_content(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    return value


def _tool_call_from_tool_use(block: object) -> JsonObject:
    tool_input = get_block_attr(block, "input", {})
    tool_call: JsonObject = {
        "id": json_text(get_block_attr(block, "id")),
        "type": "function",
        "function": {
            "name": json_text(get_block_attr(block, "name")),
            "arguments": json.dumps(tool_input)
            if is_wire_dict(tool_input)
            else str(tool_input),
        },
    }
    extra_content = get_block_attr(block, "extra_content", None)
    if isinstance(extra_content, dict) and extra_content != {}:
        extra: JsonObject = extra_content
        tool_call["extra_content"] = deepcopy(extra)
    return tool_call


@dataclass
class _PlainSegment:
    messages: list[JsonObject]


@dataclass
class _ToolTurnSegment:
    assistant_message: JsonObject
    required_tool_ids: list[str]
    deferred_blocks: list[object]
    reasoning_replay: ReasoningReplayMode


_TranscriptSegment = _PlainSegment | _ToolTurnSegment


def _tool_call_ids(tool_calls: list[JsonObject]) -> list[str]:
    ids: list[str] = []
    for tool_call in tool_calls:
        tool_id: object = tool_call.get("id")
        if tool_id is not None and str(tool_id).strip() != "":
            ids.append(str(tool_id))
    return ids


def _index_first_tool_use(blocks: Sequence[object]) -> int | None:
    for i, block in enumerate(blocks):
        if get_block_type(block) == "tool_use":
            return i
    return None


def _assert_no_forbidden_assistant_block(block: object) -> None:
    block_type = get_block_type(block)
    if block_type == "image":
        raise OpenAIConversionError(
            "Assistant image blocks are not supported for OpenAI chat conversion."
        )


def _openai_system_text(
    content: object,
    *,
    context: str,
) -> str | None:
    """Return OpenAI-compatible system text without silently dropping blocks."""
    if isinstance(content, str):
        return content
    if not is_wire_list(content):
        raise OpenAIConversionError(
            f"OpenAI chat conversion requires {context} content to be text."
        )
    if len(content) == 0:
        return None

    text_parts: list[str] = []
    for block in content:
        block_type = get_block_type(block)
        if block_type != "text":
            raise OpenAIConversionError(
                f"OpenAI chat conversion cannot represent {context} content block "
                f"{block_type!r} without data loss."
            )
        text_parts.append(str(get_block_attr(block, "text", "")))

    return "\n\n".join(text_parts)


def _openai_user_image_part(block: object) -> JsonObject:
    """Convert one Anthropic user image block without performing I/O."""
    try:
        url = portable_anthropic_image_url(get_block_attr(block, "source", {}))
    except AnthropicImageSourceError as exc:
        raise OpenAIConversionError(str(exc)) from exc

    return {"type": "image_url", "image_url": {"url": url}}


@dataclass(frozen=True)
class _OpenAIChatToolResult:
    tool_message: JsonObject
    rich_user_message: JsonObject | None = None


def _openai_chat_tool_result(
    tool_id: str, tool_content: object
) -> _OpenAIChatToolResult:
    try:
        decomposed = decompose_tool_result_content(tool_content)
    except AnthropicImageSourceError as exc:
        raise OpenAIConversionError(str(exc)) from exc

    if not decomposed.has_images:
        serialized = serialize_tool_result_content(tool_content)
        return _OpenAIChatToolResult(
            tool_message={
                "role": "tool",
                "tool_call_id": tool_id,
                "content": serialized if serialized != "" else "",
            }
        )

    rich_parts: list[JsonObject] = [
        {"type": "text", "text": image_tool_result_label(tool_id)}
    ]
    for part in decomposed.parts:
        if isinstance(part, ToolResultText):
            rich_parts.append({"type": "text", "text": part.text})
        else:
            rich_parts.append({"type": "image_url", "image_url": {"url": part.url}})

    return _OpenAIChatToolResult(
        tool_message={
            "role": "tool",
            "tool_call_id": tool_id,
            "content": IMAGE_TOOL_RESULT_MARKER,
        },
        rich_user_message=ChatToolResultImages(role="user", content=rich_parts),
    )


def _openai_user_content_parts(content: JsonValue) -> list[JsonObject]:
    """Return an owned content-part list for one converted user message."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    try:
        return deepcopy(list(json_objects(content)))
    except TypeError as exc:
        raise OpenAIConversionError(
            "OpenAI chat conversion produced unsupported user message content."
        ) from exc


def _merge_openai_user_content(
    first: JsonValue, second: JsonValue
) -> str | list[JsonObject]:
    """Combine adjacent user content while preserving multimodal part order."""
    if isinstance(first, str) and isinstance(second, str):
        return f"{first}\n\n{second}"

    first_parts = _openai_user_content_parts(first)
    second_parts = _openai_user_content_parts(second)
    first_ends_in_text = bool(first_parts) and first_parts[-1].get("type") == "text"
    second_starts_with_text = (
        bool(second_parts) and second_parts[0].get("type") == "text"
    )
    if first_ends_in_text and second_starts_with_text:
        first_text: object = first_parts[-1].get("text", "")
        second_text: object = second_parts.pop(0).get("text", "")
        first_parts[-1]["text"] = f"{first_text}\n\n{second_text}"
    return [*first_parts, *second_parts]


def _coalesce_openai_user_messages(
    messages: list[JsonObject],
) -> list[JsonObject]:
    """Combine adjacent user messages after transcript ordering is complete."""
    result: list[JsonObject] = []
    for message in messages:
        if (
            message.get("role") == "user"
            and len(result) > 0
            and result[-1].get("role") == "user"
        ):
            previous = result[-1]
            previous["content"] = _merge_openai_user_content(
                previous.get("content"), message.get("content")
            )
            continue
        result.append(message)
    return result


def _assistant_message(
    content: Sequence[object],
    *,
    reasoning_content: str | None = None,
    reasoning_replay: ReasoningReplayMode = ReasoningReplayMode.REASONING_CONTENT,
    structured_reasoning_details: bool = False,
) -> JsonObject:
    content_parts: list[str] = []
    thinking_parts: list[str] = []
    thinking_seen = False
    details: list[JsonValue] = []
    for block in content:
        block_type = get_block_type(block)
        carrier = (
            get_block_attr(block, "signature", None)
            if block_type == "thinking"
            else get_block_attr(block, "data", None)
            if block_type == "redacted_thinking"
            else None
        )
        if (record := unprotected_replay(carrier)) is not None:
            thinking_seen = True
            thinking_parts.extend(text for text, _ in readable_reasoning(record.native))
            continue
        if block_type == "text":
            text = get_block_attr(block, "text", "")
            if not isinstance(text, str):
                raise OpenAIConversionError("Anthropic text blocks must contain text.")
            content_parts.append(text)
        elif block_type == "thinking":
            signature = get_block_attr(block, "signature", None)
            thinking = get_block_attr(block, "thinking", "")
            if not isinstance(thinking, str):
                raise OpenAIConversionError(
                    "Anthropic thinking blocks must contain text."
                )
            if is_replay(signature):
                details.extend(reasoning_detail(signature))
                if has_readable_replay(signature):
                    continue
            elif isinstance(signature, str) and signature != "":
                if structured_reasoning_details:
                    details.append(
                        {
                            "type": "reasoning.text",
                            "text": thinking,
                            "signature": signature,
                        }
                    )
                    continue
                details.append({"type": "reasoning.encrypted", "data": signature})
            if reasoning_content is None:
                thinking_seen = True
                thinking_parts.append(thinking)
        elif block_type == "redacted_thinking":
            data = get_block_attr(block, "data", None)
            if isinstance(data, str) and data != "":
                details.extend(reasoning_detail(data))
        elif block_type in {
            "server_tool_use",
            "web_search_tool_result",
            "web_fetch_tool_result",
        }:
            value: object = block
            if not is_wire_dict(block):
                dump: object = getattr(block, "model_dump", None)
                if not callable(dump):
                    raise OpenAIConversionError(
                        "Anthropic hosted tool blocks require an object."
                    )
                value = dump(mode="json", exclude_none=True)
            if not is_wire_dict(value):
                raise OpenAIConversionError(
                    "Anthropic hosted tool blocks require an object."
                )
            content_parts.append(tool_history_context(value))

    content_str = "\n\n".join(content_parts)
    if content_str == "":
        content_str = " "

    msg: JsonObject = {
        "role": "assistant",
        "content": content_str,
    }
    if len(details) > 0:
        msg["reasoning_details"] = details
    if reasoning_content is not None:
        _set_replayed_reasoning(msg, reasoning_content, reasoning_replay)
    elif thinking_seen:
        _set_replayed_reasoning(msg, "\n".join(thinking_parts), reasoning_replay)

    return msg


class _OpenAIChatHistoryLedger:
    """Assemble OpenAI chat history while respecting tool-result dependencies."""

    def __init__(self) -> None:
        self._output: list[JsonObject] = []
        self._segments: list[_TranscriptSegment] = []
        self._tool_results: dict[str, _OpenAIChatToolResult] = {}

    def add_plain(self, messages: list[JsonObject]) -> None:
        if len(messages) > 0:
            self._segments.append(_PlainSegment(messages))
            self._drain_ready_segments()

    def add_tool_turn(self, segment: _ToolTurnSegment) -> None:
        self._segments.append(segment)
        self._drain_ready_segments()

    def add_user_blocks(self, blocks: Sequence[object]) -> None:
        parts: list[JsonObject] = []
        for block in blocks:
            kind = get_block_type(block)
            if kind == "text":
                parts.append(
                    {
                        "type": "text",
                        "text": json_text(get_block_attr(block, "text", "")),
                    }
                )
            elif kind == "image":
                parts.append(_openai_user_image_part(block))
            elif kind == "document":
                parts.append({"type": "text", "text": document_text(block)})
            elif kind == "tool_result":
                self._add_user_content(parts)
                parts = []
                self._record_tool_result(block)
        self._add_user_content(parts)
        self._drain_ready_segments()

    def finish(self) -> list[JsonObject]:
        missing = self._missing_required_tool_ids()
        if len(missing) > 0:
            raise OpenAIConversionError(
                "OpenAI chat conversion cannot replay incomplete tool history; "
                f"missing tool_result blocks for tool_use ids: {missing}"
            )
        return self._output

    def _add_user_content(self, parts: list[JsonObject]) -> None:
        if len(parts) == 0:
            return
        content: str | list[JsonObject] = parts
        if all(part["type"] == "text" for part in parts):
            content = "\n".join(json_text(part["text"]) for part in parts)
        self.add_plain([{"role": "user", "content": content}])

    def _record_tool_result(self, block: object) -> None:
        tool_id = get_block_attr(block, "tool_use_id")
        if not isinstance(tool_id, str):
            raise OpenAIConversionError("OpenAI chat replay requires a tool result ID.")
        converted = _openai_chat_tool_result(
            tool_id, get_block_attr(block, "content", "")
        )
        if self._has_pending_tool_id(tool_id):
            self._tool_results[tool_id] = converted
        else:
            messages = [converted.tool_message]
            if converted.rich_user_message is not None:
                messages.append(converted.rich_user_message)
            self.add_plain(messages)

    def _drain_ready_segments(self) -> None:
        while len(self._segments) > 0:
            segment = self._segments[0]
            if isinstance(segment, _PlainSegment):
                self._output.extend(segment.messages)
                del self._segments[0]
                continue
            if any(
                tool_id not in self._tool_results
                for tool_id in segment.required_tool_ids
            ):
                return
            del self._segments[0]
            self._output.append(segment.assistant_message)
            results = [
                self._tool_results.pop(tool_id) for tool_id in segment.required_tool_ids
            ]
            self._output.extend(result.tool_message for result in results)
            self._output.extend(
                result.rich_user_message
                for result in results
                if result.rich_user_message is not None
            )
            if len(segment.deferred_blocks) > 0:
                self._output.append(
                    _assistant_message(
                        segment.deferred_blocks,
                        reasoning_replay=segment.reasoning_replay,
                    )
                )

    def _missing_required_tool_ids(self) -> list[str]:
        missing: list[str] = []
        for segment in self._segments:
            if not isinstance(segment, _ToolTurnSegment):
                continue
            missing.extend(
                tool_id
                for tool_id in segment.required_tool_ids
                if tool_id not in self._tool_results
            )
        return missing

    def _has_pending_tool_id(self, tool_id: str) -> bool:
        return any(
            isinstance(segment, _ToolTurnSegment)
            and tool_id in segment.required_tool_ids
            for segment in self._segments
        )


class AnthropicToOpenAIConverter:
    """Convert Anthropic message format to OpenAI-compatible format."""

    @staticmethod
    def convert_messages(
        messages: Sequence[_MessageInput],
        *,
        reasoning_replay: ReasoningReplayMode = ReasoningReplayMode.REASONING_CONTENT,
        structured_reasoning_details: bool = False,
    ) -> list[JsonObject]:
        ledger = _OpenAIChatHistoryLedger()

        for msg in messages:
            role = msg.role
            content = msg.content
            reasoning_content = _clean_reasoning_content(
                getattr(msg, "reasoning_content", None)
            )

            if role == "user" and is_wire_list(content):
                ledger.add_user_blocks(content)
                continue

            segments = AnthropicToOpenAIConverter._convert_message_to_segments(
                role,
                content,
                reasoning_content=reasoning_content,
                reasoning_replay=reasoning_replay,
                structured_reasoning_details=structured_reasoning_details,
            )
            for segment in segments:
                if isinstance(segment, _PlainSegment):
                    ledger.add_plain(segment.messages)
                else:
                    ledger.add_tool_turn(segment)

        ordered_messages = ledger.finish()
        closed_messages = close_chat_tool_result_turns(ordered_messages)
        return _coalesce_openai_user_messages(closed_messages)

    @staticmethod
    def _convert_message_to_segments(
        role: str,
        content: object,
        *,
        reasoning_content: str | None,
        reasoning_replay: ReasoningReplayMode,
        structured_reasoning_details: bool = False,
    ) -> list[_TranscriptSegment]:
        if role == "assistant" and is_wire_list(content):
            try:
                validate_hosted_tool_history(
                    [
                        {
                            "type": get_block_type(block),
                            "id": get_block_attr(block, "id", None),
                            "tool_use_id": get_block_attr(block, "tool_use_id", None),
                        }
                        for block in content
                    ]
                )
            except HistoryReplayError as error:
                raise OpenAIConversionError(str(error)) from error
            for block in content:
                _assert_no_forbidden_assistant_block(block)
            if (first_i := _index_first_tool_use(content)) is not None:
                return [
                    AnthropicToOpenAIConverter._convert_assistant_message_with_split(
                        content,
                        first_tool_index=first_i,
                        reasoning_content=reasoning_content,
                        reasoning_replay=reasoning_replay,
                        structured_reasoning_details=structured_reasoning_details,
                    )
                ]
            message = _assistant_message(
                content,
                reasoning_content=reasoning_content,
                reasoning_replay=reasoning_replay,
                structured_reasoning_details=structured_reasoning_details,
            )
            return [_PlainSegment([message])]
        if isinstance(content, str):
            converted: JsonObject = {"role": role, "content": content}
            if role == "assistant" and reasoning_content is not None:
                _set_replayed_reasoning(converted, reasoning_content, reasoning_replay)
            return [_PlainSegment([converted])]
        if is_wire_list(content):
            return []
        return [_PlainSegment([{"role": role, "content": str(content)}])]

    @staticmethod
    def _convert_assistant_message_with_split(
        content: Sequence[object],
        *,
        first_tool_index: int,
        reasoning_content: str | None,
        reasoning_replay: ReasoningReplayMode,
        structured_reasoning_details: bool = False,
    ) -> _ToolTurnSegment:
        pre = [
            block
            for index, block in enumerate(content)
            if index < first_tool_index
            or get_block_type(block) in {"thinking", "redacted_thinking"}
        ]
        tool_calls = [
            _tool_call_from_tool_use(block)
            for block in content
            if get_block_type(block) == "tool_use"
        ]
        deferred_blocks = [
            block
            for block in content[first_tool_index + 1 :]
            if get_block_type(block)
            not in {"tool_use", "thinking", "redacted_thinking"}
        ]

        pre_msg = _assistant_message(
            pre,
            reasoning_content=reasoning_content,
            reasoning_replay=reasoning_replay,
            structured_reasoning_details=structured_reasoning_details,
        )
        pre_msg["tool_calls"] = tool_calls
        if pre_msg.get("content") == " ":
            pre_msg["content"] = ""
        return _ToolTurnSegment(
            assistant_message=pre_msg,
            required_tool_ids=_tool_call_ids(tool_calls),
            deferred_blocks=deferred_blocks,
            reasoning_replay=reasoning_replay,
        )

    @staticmethod
    def convert_tools(tools: Sequence[_ToolInput]) -> list[JsonObject]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": text_or(tool.description, ""),
                    "parameters": translate_tool_schema_patterns(
                        _tool_input_schema(tool)
                    ),
                },
            }
            for tool in tools
        ]

    @staticmethod
    def convert_tool_choice(tool_choice: JsonValue) -> JsonValue:
        if not isinstance(tool_choice, dict):
            return tool_choice

        choice_type = tool_choice.get("type")
        if choice_type == "tool":
            name = tool_choice.get("name")
            if bool(name):
                return {"type": "function", "function": {"name": name}}
        if choice_type == "any":
            return "required"
        if choice_type in {"auto", "none", "required"}:
            return choice_type
        if choice_type == "function" and isinstance(tool_choice.get("function"), dict):
            return tool_choice

        return tool_choice

    @staticmethod
    def convert_system_prompt(system: object) -> JsonObject | None:
        if system is None:
            return None
        system_text = _openai_system_text(
            system,
            context="the top-level Anthropic system prompt",
        )
        if system_text is None:
            return None
        if isinstance(system, list):
            system_text = system_text.strip()
        return {"role": "system", "content": system_text}


def build_base_request_body(
    request_data: MessagesRequest,
    *,
    default_max_tokens: int | None = None,
    reasoning_replay: ReasoningReplayMode = ReasoningReplayMode.REASONING_CONTENT,
    structured_reasoning_details: bool = False,
) -> JsonObject:
    """Build the common parts of an OpenAI-format request body."""
    _openai_reject_native_only_top_level_fields(request_data)
    messages = AnthropicToOpenAIConverter.convert_messages(
        request_data.messages,
        reasoning_replay=reasoning_replay,
        structured_reasoning_details=structured_reasoning_details,
    )

    system = request_data.system
    if system is not None and len(system) > 0:
        system_msg = AnthropicToOpenAIConverter.convert_system_prompt(system)
        if system_msg is not None and len(system_msg) > 0:
            messages.insert(0, system_msg)

    body: JsonObject = {"model": request_data.model, "messages": messages}

    max_tokens = request_data.max_tokens
    set_if_not_none(
        body,
        "max_tokens",
        max_tokens if max_tokens not in (None, 0) else default_max_tokens,
    )
    set_if_not_none(body, "temperature", request_data.temperature)
    set_if_not_none(body, "top_p", request_data.top_p)

    stop_sequences = request_data.stop_sequences
    if stop_sequences is not None and len(stop_sequences) > 0:
        body["stop"] = stop_sequences

    tools = request_data.tools
    if tools is not None and len(tools) > 0:
        body["tools"] = AnthropicToOpenAIConverter.convert_tools(tools)
    tool_choice = resolve_anthropic_tool_choice(tools, request_data.tool_choice)
    if tool_choice is not None and len(tool_choice) > 0:
        body["tool_choice"] = AnthropicToOpenAIConverter.convert_tool_choice(
            tool_choice
        )
        if tool_choice.get("disable_parallel_tool_use") is True:
            body["parallel_tool_calls"] = False

    return body
