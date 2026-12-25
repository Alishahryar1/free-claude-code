"""Bounded, request-local evidence of output released to a stream consumer."""

from collections.abc import Mapping
from copy import deepcopy
from decimal import Decimal
from typing import Literal

import simplejson

from free_claude_code.core.text import text_or

from .chat_completions.response import ChatResponseAccumulator, chat_delta
from .gemini.response import gemini_parts
from .history_replay import (
    protected_reasoning,
    readable_reasoning,
    unprotected_replay,
)
from .json_types import (
    DecimalJsonObject,
    DecimalJsonValue,
    json_array_or_empty,
    json_index,
    json_object,
    json_object_or_empty,
    json_objects,
    json_objects_or_empty,
    json_text,
)
from .openai_responses import is_client_call
from .recovery_limits import RECOVERY_RETENTION_BYTES
from .stream_recovery import CompletedCall, ContinuationSeed, DeliveredPrefix
from .token_estimation import estimate_text_tokens


def is_structured_text_format(value: DecimalJsonValue) -> bool:
    return isinstance(value, dict) and value.get("type") in (
        "json_schema",
        "json_object",
    )


def responses_text_constraint(data: Mapping[str, DecimalJsonValue]) -> str | None:
    """Identify public text contracts that cannot survive synthetic completion."""
    response = data.get("response")
    response = response if isinstance(response, dict) else {}
    text = response.get("text")
    if isinstance(text, dict) and is_structured_text_format(text.get("format")):
        return "structured_output"
    part = data.get("part")
    if bool(data.get("logprobs")) or (
        isinstance(part, dict) and bool(part.get("logprobs"))
    ):
        return "text_logprobs"
    items = [data.get("item"), *json_array_or_empty(response.get("output"))]
    if any(
        part.get("logprobs")
        for item in items
        if isinstance(item, dict)
        for part in json_objects_or_empty(item.get("content"))
    ):
        return "text_logprobs"
    return None


class DeliveredResponse:
    """Track this response only; the harness continues to own conversation history."""

    def __init__(
        self, wire_api: Literal["messages", "responses", "gemini", "chat"]
    ) -> None:
        self.wire_api = wire_api
        self.items: dict[int, DecimalJsonObject] = {}
        self.closed: set[int] = set()
        self._text_closed: set[tuple[int, str, int]] = set()
        self._part_closed: set[tuple[int, str, int]] = set()
        self.header: DecimalJsonObject = {}
        self.unsafe_reason: str | None = None
        self._text_constraint: str | None = None
        self._bytes = 0
        self._limited = False
        self._limited_output_tokens = 0
        self.progress = 0
        self._completed_calls: set[CompletedCall] = set()
        self._chat_response = ChatResponseAccumulator() if wire_api == "chat" else None

    def _retain(self, value: object) -> bool:
        if self._limited:
            return False
        self._bytes += len(
            simplejson.dumps(value, use_decimal=True, ensure_ascii=False).encode(
                "utf-8"
            )
        )
        if self._bytes > RECOVERY_RETENTION_BYTES:
            self._limited_output_tokens = self.output_tokens()
            self._limited = True
            self.unsafe_reason = "retention_limit"
            self.items.clear()
            self._completed_calls.clear()
            self.closed.clear()
            self._text_closed.clear()
            self._part_closed.clear()
            return False
        return True

    @property
    def retention_exhausted(self) -> bool:
        return self._limited

    def observe(
        self, data: Mapping[str, DecimalJsonValue], *, count_progress: bool = True
    ) -> None:
        if self.wire_api == "chat":
            self._chat(data, count_progress=count_progress)
            return
        if self.wire_api == "gemini":
            self._gemini(data, count_progress=count_progress)
            return
        kind = data.get("type", "")
        if not isinstance(kind, str):
            self.unsafe_reason = "unknown_event"
            return
        if kind in {"message_start", "response.created"} and len(self.header) == 0:
            self.header = deepcopy(
                json_object(data.get("message", data.get("response", {})))
            )
        delta = data.get("delta", "")
        text = (
            delta
            if isinstance(delta, str)
            else "".join(
                json_text(delta.get(field, ""))
                for field in ("text", "thinking", "partial_json")
            )
            if isinstance(delta, dict)
            else ""
        )
        started_tool_use = False
        if kind == "content_block_start":
            block = json_object(data.get("content_block", {}))
            started_tool_use = block.get("type") == "tool_use"
            text += json_text(block.get("text", "")) + json_text(
                block.get("thinking", "")
            )
            if (
                block.get("type") == "redacted_thinking"
                and (record := unprotected_replay(block.get("data"))) is not None
            ):
                text += "".join(text for text, _ in readable_reasoning(record.native))
        if count_progress and (
            text != ""
            or self._new_snapshot_text(data)
            or bool(json_object(data.get("part", {})).get("refusal"))
            or (kind == "response.refusal.done" and bool(data.get("refusal")))
            or started_tool_use
            or (
                kind == "response.output_item.done"
                and is_client_call(json_object(data.get("item", {})))
            )
        ):
            self.progress += 1
        if not self._limited:
            if self.wire_api == "messages":
                self._messages(kind, data)
            else:
                self._responses(kind, data)
        if self._limited:
            self._limited_output_tokens += estimate_text_tokens(text)

    def _chat(
        self, data: Mapping[str, DecimalJsonValue], *, count_progress: bool
    ) -> None:
        if "error" in data:
            return
        if len(self.header) == 0:
            self.header = {
                key: deepcopy(data[key])
                for key in ("id", "model", "created", "object")
                if key in data
            }
        if data.get("usage") is not None:
            self.header["usage"] = deepcopy(data["usage"])
        for choice in json_objects(data.get("choices", [])):
            delta = chat_delta(choice)
            if count_progress and any(
                value for key, value in delta.items() if key != "role"
            ):
                self.progress += 1
            if choice["index"] != 0:
                self.unsafe_reason = "multiple_choices"
            if choice.get("logprobs") is not None:
                self._text_constraint = "text_logprobs"
            if protected_reasoning(delta):
                self.unsafe_reason = "opaque_reasoning"
            if any(
                key
                not in {
                    "role",
                    "content",
                    "tool_calls",
                    "reasoning",
                    "reasoning_content",
                    "reasoning_details",
                }
                and value is not None
                for key, value in delta.items()
            ):
                self.unsafe_reason = "unsupported_output"
            if delta.get("content") is not None and not isinstance(
                delta["content"], str
            ):
                self.unsafe_reason = "unsupported_output"
            if choice.get("finish_reason") is not None:
                self.closed.add(json_index(choice["index"]))
        if not self._retain(data):
            self._chat_response = None
            return
        assert self._chat_response is not None
        self._chat_response.feed(data)
        self.items = {
            index: json_object(choice["message"])
            for index, choice in self._chat_response.choices.items()
        }

    def _gemini(
        self, data: Mapping[str, DecimalJsonValue], *, count_progress: bool
    ) -> None:
        if len(self.header) == 0:
            self.header = {
                key: data[key] for key in ("responseId", "modelVersion") if key in data
            }
        parts = gemini_parts(data)
        if count_progress and any(
            bool(part.get("text")) or bool(part.get("functionCall")) for part in parts
        ):
            self.progress += 1
        for part in parts:
            if not self._retain(part):
                self._limited_output_tokens += estimate_text_tokens(
                    json_text(part.get("text", ""))
                )
                continue
            if bool(part.get("thoughtSignature")):
                self.unsafe_reason = "opaque_reasoning"
            if any(
                key not in {"text", "thought", "thoughtSignature", "functionCall"}
                for key in part
            ):
                self.unsafe_reason = "unsupported_output"
            index = max(self.items, default=-1) + 1
            previous = self.items.get(index - 1)
            if (
                previous is not None
                and "text" in part
                and "text" in previous
                and set(part) <= {"text", "thought"}
                and set(previous) <= {"text", "thought"}
                and part.get("thought", False) == previous.get("thought", False)
            ):
                previous["text"] = json_text(previous["text"]) + json_text(part["text"])
            else:
                self.items[index] = deepcopy(part)
                self.closed.add(index)

    def _new_snapshot_text(self, data: Mapping[str, DecimalJsonValue]) -> bool:
        """Cumulative text is progress only when it adds published characters."""
        kind = data.get("type")
        index = data.get("output_index")
        recorded = self.items.get(index, {}) if isinstance(index, int) else {}
        previous = json_array_or_empty(recorded.get("content"))
        if kind in ("response.output_item.added", "response.output_item.done"):
            item = json_object(data.get("item", {}))
            if item.get("type") != "message":
                return False
            parts = enumerate(json_objects_or_empty(item.get("content")))
        elif kind in ("response.content_part.added", "response.content_part.done"):
            parts = [
                (
                    json_index(data.get("content_index", 0)),
                    json_object(data.get("part", {})),
                )
            ]
        elif kind == "response.output_text.done":
            parts = [
                (
                    json_index(data.get("content_index", 0)),
                    {"type": "output_text", "text": data.get("text", "")},
                )
            ]
        else:
            return False
        return any(
            part.get("type") == "output_text"
            and len(json_text(part.get("text", "")))
            > len(
                json_text(json_object(previous[index]).get("text", ""))
                if index < len(previous)
                else ""
            )
            for index, part in parts
        )

    def _messages(self, kind: str, data: Mapping[str, DecimalJsonValue]) -> None:
        index = data.get("index")
        if not isinstance(index, int):
            if kind not in {
                "message_start",
                "message_delta",
                "message_stop",
                "ping",
                "error",
            }:
                self.unsafe_reason = "unknown_event"
            return
        if kind == "content_block_start":
            block = json_object(data.get("content_block", {}))
            if not self._retain(block):
                return
            self.items[index] = deepcopy(block)
            if block.get("type") not in {
                "text",
                "thinking",
                "redacted_thinking",
                "tool_use",
            }:
                self.unsafe_reason = "native_content"
            if bool(block.get("signature")) or block.get("type") == "redacted_thinking":
                value = (
                    block.get("data")
                    if block.get("type") == "redacted_thinking"
                    else block.get("signature")
                )
                if unprotected_replay(value) is None:
                    self.unsafe_reason = "opaque_reasoning"
        elif kind == "content_block_delta":
            delta = json_object(data.get("delta", {}))
            if not self._retain(delta):
                return
            block = self.items.get(index)
            if block is None:
                self.unsafe_reason = "missing_block"
                return
            field = {
                "text_delta": "text",
                "thinking_delta": "thinking",
                "input_json_delta": "partial_json",
            }.get(json_text(delta.get("type", "")))
            if field not in (None, ""):
                block[field] = json_text(block.get(field, "")) + json_text(
                    delta.get(field, "")
                )
            elif delta.get("type") == "signature_delta":
                block["signature"] = json_text(block.get("signature", "")) + json_text(
                    delta.get("signature", "")
                )
                if (
                    block["signature"] != ""
                    and unprotected_replay(block["signature"]) is None
                ):
                    self.unsafe_reason = "opaque_delta"
            else:
                self.unsafe_reason = "opaque_delta"
        elif kind == "content_block_stop":
            self.closed.add(index)

    def _responses(self, kind: str, data: Mapping[str, DecimalJsonValue]) -> None:
        if self._text_constraint in (None, ""):
            self._text_constraint = responses_text_constraint(data)
        index = data.get("output_index")
        if not isinstance(index, int):
            if kind not in {
                "response.created",
                "response.in_progress",
                "response.completed",
                "response.incomplete",
                "response.failed",
                "response.error",
                "error",
                "ping",
            }:
                self.unsafe_reason = "unknown_event"
            return
        if kind in {"response.output_item.added", "response.output_item.done"}:
            item = json_object(data.get("item", {}))
            if not self._retain(item):
                return
            self.items[index] = deepcopy(item)
            if item.get("type") not in {"message", "reasoning"} and not is_client_call(
                item
            ):
                self.unsafe_reason = "native_content"
            if (
                bool(item.get("encrypted_content"))
                and unprotected_replay(item["encrypted_content"]) is None
            ):
                self.unsafe_reason = "opaque_reasoning"
            if any(
                part.get("type") == "refusal"
                for part in json_objects_or_empty(item.get("content"))
            ):
                self.unsafe_reason = "refusal"
            if kind.endswith(".done"):
                self.closed.add(index)
        elif kind in {
            "response.content_part.added",
            "response.reasoning_summary_part.added",
            "response.content_part.done",
            "response.reasoning_summary_part.done",
        }:
            part = json_object(data.get("part", {}))
            if not self._retain(part) or (
                kind.endswith(".done")
                and not self._retain(
                    (
                        kind,
                        index,
                        data.get("content_index", data.get("summary_index", 0)),
                    )
                )
            ):
                return
            item = self.items.get(index)
            if item is None:
                self.unsafe_reason = "missing_item"
                return
            field = "summary" if "reasoning" in kind else "content"
            position = json_index(
                data.get("summary_index" if field == "summary" else "content_index", 0)
            )
            parts = json_array_or_empty(item.get(field))
            item[field] = parts
            while len(parts) <= position:
                parts.append({})
            parts[position] = deepcopy(part)
            if kind.endswith(".done"):
                self._part_closed.add((index, field, position))
            if part.get("type") == "refusal":
                self.unsafe_reason = "refusal"
            elif part.get("type") not in {
                "output_text",
                "summary_text",
                "reasoning_text",
            }:
                self.unsafe_reason = "native_content"
        elif kind in {
            "response.output_text.delta",
            "response.reasoning_summary_text.delta",
            "response.reasoning_text.delta",
            "response.refusal.delta",
            "response.output_text.done",
            "response.reasoning_summary_text.done",
            "response.reasoning_text.done",
            "response.refusal.done",
        }:
            done = kind.endswith(".done")
            text_field = "refusal" if "refusal" in kind else "text"
            delta = json_text(data.get(text_field if done else "delta", ""))
            if not self._retain(delta) or (
                done
                and not self._retain(
                    (
                        kind,
                        index,
                        data.get("content_index", data.get("summary_index", 0)),
                    )
                )
            ):
                return
            item = self.items.get(index)
            if item is None:
                self.unsafe_reason = "missing_item"
                return
            field = "summary" if "reasoning_summary" in kind else "content"
            position = json_index(
                data.get("summary_index" if field == "summary" else "content_index", 0)
            )
            parts = json_array_or_empty(item.get(field))
            item[field] = parts
            while len(parts) <= position:
                parts.append(
                    {
                        "type": "summary_text"
                        if field == "summary"
                        else "reasoning_text"
                        if "reasoning" in kind
                        else "refusal"
                        if text_field == "refusal"
                        else "output_text",
                        text_field: "",
                    }
                )
            part = json_object(parts[position])
            part[text_field] = (
                delta if done else json_text(part.get(text_field, "")) + delta
            )
            if done:
                self._text_closed.add((index, field, position))
            if text_field == "refusal":
                self.unsafe_reason = "refusal"
        elif kind.endswith(".delta") and kind not in {
            "response.function_call_arguments.delta",
            "response.custom_tool_call_input.delta",
        }:
            self.unsafe_reason = "native_delta"
        elif kind not in {
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.custom_tool_call_input.delta",
            "response.custom_tool_call_input.done",
        }:
            self.unsafe_reason = "unknown_event"

    def complete_calls(self, calls: tuple[CompletedCall, ...]) -> None:
        if not self._limited:
            self._completed_calls.update(calls)

    def snapshot(self) -> DeliveredPrefix:
        text: list[str] = []
        thinking: list[str] = []
        has_calls = bool(self._completed_calls)
        for _, item in sorted(self.items.items()):
            kind = item.get("type")
            if self.wire_api == "chat":
                if isinstance(item.get("content"), str):
                    text.append(json_text(item["content"]))
                thinking.extend(value for value, _ in readable_reasoning(item))

            elif self.wire_api == "gemini":
                if "text" in item:
                    (thinking if bool(item.get("thought")) else text).append(
                        json_text(item["text"])
                    )

            elif self.wire_api == "messages":
                if kind == "text":
                    text.append(json_text(item.get("text", "")))
                elif kind == "thinking":
                    thinking.append(json_text(item.get("thinking", "")))
                elif (
                    kind == "redacted_thinking"
                    and (record := unprotected_replay(item.get("data"))) is not None
                ):
                    thinking.extend(
                        text for text, _ in readable_reasoning(record.native)
                    )

            elif kind == "message":
                text.extend(
                    json_text(part.get("text", ""))
                    for part in json_objects_or_empty(item.get("content"))
                )
            elif kind == "reasoning":
                record = unprotected_replay(item.get("encrypted_content"))
                thinking.extend(
                    value
                    for value, _ in readable_reasoning(
                        record.native if record is not None else item
                    )
                )

        unsafe_reason = text_or(self._text_constraint, self.unsafe_reason)
        return DeliveredPrefix(
            "".join(text),
            "".join(thinking),
            has_calls,
            unsafe_reason is None,
            self.can_handoff,
            unsafe_reason,
            retained_bytes=self._bytes,
            continuation=ContinuationSeed(
                self.wire_api, tuple(item for _, item in sorted(self.items.items()))
            ),
        )

    def output_tokens(self, output: list[DecimalJsonObject] | None = None) -> int:
        if output is None and self._limited:
            return self._limited_output_tokens
        return estimate_text_tokens(
            simplejson.dumps(
                list(self.items.values()) if output is None else output,
                use_decimal=True,
                ensure_ascii=False,
            )
        )

    @property
    def can_handoff(self) -> bool:
        if self._text_constraint not in (None, "") or self.unsafe_reason not in {
            None,
            "opaque_reasoning",
            "opaque_delta",
        }:
            return False
        return all(
            index in self.closed
            for index, item in self.items.items()
            if item.get("type") in {"thinking", "redacted_thinking", "reasoning"}
        )

    def closing_events(self) -> list[DecimalJsonObject]:
        if self.wire_api in {"gemini", "chat"}:
            return []
        events: list[DecimalJsonObject] = []
        for index, item in sorted(self.items.items()):
            if index in self.closed:
                continue
            if self.wire_api == "messages":
                events.append({"type": "content_block_stop", "index": index})
            else:
                for field in ("content", "summary"):
                    for position, part in enumerate(
                        json_objects_or_empty(item.get(field))
                    ):
                        key = (index, field, position)
                        if key in self._part_closed:
                            continue
                        summary = field == "summary"
                        identity = {
                            "item_id": item["id"],
                            "output_index": index,
                            "summary_index" if summary else "content_index": position,
                        }
                        if key not in self._text_closed:
                            text_kind = (
                                "response.reasoning_summary_text.done"
                                if summary
                                else "response.reasoning_text.done"
                                if part.get("type") == "reasoning_text"
                                else "response.output_text.done"
                            )
                            events.append(
                                {
                                    "type": text_kind,
                                    **identity,
                                    "text": part.get("text", ""),
                                }
                            )
                        if part.get("type") != "reasoning_text":
                            events.append(
                                {
                                    "type": "response.reasoning_summary_part.done"
                                    if summary
                                    else "response.content_part.done",
                                    **identity,
                                    "part": deepcopy(part),
                                }
                            )
                closed_item = {**deepcopy(item), "status": "completed"}
                events.append(
                    {
                        "type": "response.output_item.done",
                        "output_index": index,
                        "item": closed_item,
                    }
                )
        return events

    def handoff_events(self) -> list[DecimalJsonObject]:
        """Signal handoff; the public writer fills output and usage after closure."""
        if self.wire_api == "chat":
            return [
                {
                    **deepcopy(self.header),
                    "choices": [
                        {"index": 0, "delta": {}, "finish_reason": "tool_calls"}
                    ],
                }
            ]
        if self.wire_api == "gemini":
            return [
                {
                    **deepcopy(self.header),
                    "candidates": [{"index": 0, "finishReason": "STOP"}],
                }
            ]
        if self.wire_api == "messages":
            return [
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                    "usage": {},
                },
                {"type": "message_stop"},
            ]
        response = {
            **deepcopy(self.header),
            "status": "completed",
        }
        return [{"type": "response.completed", "response": response}]

    def usage(self, output: list[DecimalJsonObject] | None = None) -> DecimalJsonObject:
        initial = deepcopy(json_object_or_empty(self.header.get("usage")))
        reported_input = initial.get("input_tokens")
        input_tokens = (
            reported_input if isinstance(reported_input, (int, float, Decimal)) else 0
        )
        output_tokens = self.output_tokens(output)
        return {
            **initial,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
