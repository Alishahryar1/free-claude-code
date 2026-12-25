"""Translate upstream OpenAI Responses events into Anthropic Messages SSE."""

from dataclasses import dataclass, field

from free_claude_code.core.anthropic.streaming import AnthropicStreamLedger
from free_claude_code.core.anthropic.usage import anthropic_input_usage_fields
from free_claude_code.core.history_replay import (
    ReplayOrigin,
    ReplayRecord,
    encode_replay,
)
from free_claude_code.core.json_types import JsonObject
from free_claude_code.core.openai_tool_names import OpenAIToolNameCodec
from free_claude_code.core.text import text_or


class ResponsesStreamFailure(RuntimeError):
    """An upstream Responses stream reported a terminal failure."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        body: JsonObject | None = None,
        event_type: str | None = None,
        payload: JsonObject | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.body = body
        self.event_type = event_type
        self.payload = payload


@dataclass(slots=True)
class _ToolState:
    tool_index: int
    call_id: str
    name: str
    started: bool = False
    received_delta: bool = False
    stopped: bool = False


@dataclass(slots=True)
class _ReasoningState:
    block_index: int | None = None
    parts: dict[tuple[str, int], str] = field(default_factory=dict)
    stopped: bool = False


class ResponsesProviderStream:
    """Stateful one-way adapter for one upstream response."""

    def __init__(
        self,
        *,
        message_id: str,
        model: str,
        input_tokens: int,
        origin: ReplayOrigin,
        log_raw_events: bool = False,
        tool_names: OpenAIToolNameCodec | None = None,
        pad_empty: bool = True,
    ) -> None:
        self.ledger = AnthropicStreamLedger(
            message_id,
            model,
            input_tokens,
            log_raw_events=log_raw_events,
        )
        self.completed = False
        self._origin = origin
        self._pad_empty = pad_empty
        self.generated_output = False
        self._tool_names = (
            tool_names if tool_names is not None else OpenAIToolNameCodec.from_names(())
        )
        self._tools: dict[str, _ToolState] = {}
        self._reasoning: dict[str, _ReasoningState] = {}
        self._refusals: dict[tuple[str, int], str] = {}

    def start(self) -> list[str]:
        """Return the Anthropic message_start event."""

        return [self.ledger.message_start()]

    def feed(self, event_type: str, data: JsonObject) -> list[str]:
        """Consume one Responses event and return zero or more Anthropic events."""

        if self.completed:
            return []
        if event_type == "response.output_item.added":
            return self._item_added(data)
        if event_type in {
            "response.reasoning_text.delta",
            "response.reasoning_summary_text.delta",
        }:
            return self._reasoning_delta(
                data, summary=event_type == "response.reasoning_summary_text.delta"
            )
        if event_type == "response.output_text.delta":
            return self._text_delta(data)
        if event_type in {"response.refusal.delta", "response.refusal.done"}:
            complete = event_type == "response.refusal.done"
            return self._refusal_text(
                _string(data.get("item_id")),
                _part_index(data.get("content_index")),
                _string(data.get("refusal" if complete else "delta")),
                complete=complete,
            )
        if event_type == "response.function_call_arguments.delta":
            return self._tool_delta(data)
        if event_type == "response.output_item.done":
            return self._item_done(data)
        if event_type in {"response.completed", "response.incomplete"}:
            return self._finish(data, incomplete=event_type == "response.incomplete")
        if event_type in {"response.failed", "error", "response.error"}:
            raise responses_stream_failure_from_event(event_type, data)
        return []

    def _item_added(self, data: JsonObject) -> list[str]:
        item = data.get("item")
        if not isinstance(item, dict):
            return []
        item_id = _string(item.get("id"))
        if item.get("type") == "function_call" and item_id != "":
            self._tools[item_id] = _ToolState(
                tool_index=len(self._tools),
                call_id=text_or(_string(item.get("call_id")), item_id),
                name=self._tool_names.decode(_string(item.get("name"))),
            )
        if item.get("type") == "message" and self.ledger.blocks.text_started:
            return [self.ledger.stop_text_block()]
        if item.get("type") == "reasoning":
            return self._item_readable(item, completed=False)
        return []

    def _reasoning_delta(self, data: JsonObject, *, summary: bool = False) -> list[str]:
        delta = data.get("delta")
        if not isinstance(delta, str) or delta == "":
            return []
        state = self._reasoning.setdefault(
            _string(data.get("item_id")), _ReasoningState()
        )
        field_name = "summary" if summary else "content"
        key = (field_name, _part_index(data.get(field_name + "_index")))
        events = self._ensure_reasoning_started(state, completed=False)
        state.parts[key] = state.parts.get(key, "") + delta
        assert state.block_index is not None
        events.append(
            self.ledger.content_block_delta(state.block_index, "thinking_delta", delta)
        )
        self.generated_output = True
        return events

    def _ensure_reasoning_started(
        self, state: _ReasoningState, *, completed: bool
    ) -> list[str]:
        events = [] if completed else self._close_text()
        if state.block_index is None:
            state.block_index = self.ledger.blocks.allocate_index()
            events.append(
                self.ledger.content_block_start(state.block_index, "thinking")
            )
            self.generated_output = True
        return events

    def _item_readable(self, item: JsonObject, *, completed: bool) -> list[str]:
        item_id = _string(item.get("id"))
        state = self._reasoning.setdefault(item_id, _ReasoningState())
        events: list[str] = []
        for field_name in ("content", "summary"):
            parts = item.get(field_name)
            if not isinstance(parts, list):
                continue
            text_parts = [
                (index, part["text"])
                for index, part in enumerate(parts)
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            ]
            for index, text in text_parts:
                key = (field_name, index)
                previous = state.parts.get(key, "")
                state.parts[key] = text
                if text == "":
                    continue
                remaining = text.removeprefix(previous)
                if remaining != "":
                    events.extend(
                        self._ensure_reasoning_started(state, completed=completed)
                    )
                    assert state.block_index is not None
                    events.append(
                        self.ledger.content_block_delta(
                            state.block_index, "thinking_delta", remaining
                        )
                    )
        return events

    def _close_text(self) -> list[str]:
        return (
            [self.ledger.stop_text_block()] if self.ledger.blocks.text_started else []
        )

    def _text_delta(self, data: JsonObject) -> list[str]:
        delta = data.get("delta")
        if not isinstance(delta, str) or delta == "":
            return []
        events = (
            [] if self.ledger.blocks.text_started else [self.ledger.start_text_block()]
        )
        events.append(self.ledger.emit_text_delta(delta))
        self.generated_output = True
        return events

    def _refusal_text(
        self, item_id: str, index: int, text: str, *, complete: bool
    ) -> list[str]:
        key = (item_id, index)
        previous = self._refusals.get(key, "")
        self._refusals[key] = text if complete else previous + text
        return self._text_delta(
            {"delta": text.removeprefix(previous) if complete else text}
        )

    def _message_refusal(self, item: JsonObject) -> list[str]:
        parts = item.get("content")
        if item.get("type") != "message" or not isinstance(parts, list):
            return []
        return [
            event
            for index, part in enumerate(parts)
            if isinstance(part, dict) and part.get("type") == "refusal"
            for event in self._refusal_text(
                _string(item.get("id")),
                index,
                _string(part.get("refusal")),
                complete=True,
            )
        ]

    def _tool_delta(self, data: JsonObject) -> list[str]:
        item_id = _string(data.get("item_id"))
        delta = data.get("delta")
        if item_id == "" or not isinstance(delta, str):
            return []
        state = self._tools.get(item_id)
        if state is None:
            state = _ToolState(
                tool_index=len(self._tools),
                call_id=item_id,
                name="",
            )
            self._tools[item_id] = state
        events = [] if state.started else self._close_text()
        events.extend(self._ensure_tool_started(state))
        if delta != "":
            events.append(self.ledger.emit_tool_delta(state.tool_index, delta))
            state.received_delta = True
            self.generated_output = True
        return events

    def _item_done(self, data: JsonObject) -> list[str]:
        item = data.get("item")
        if not isinstance(item, dict):
            return []
        item_type = item.get("type")
        item_id = _string(item.get("id"))
        if item_type == "message":
            return self._message_refusal(item)
        if item_type == "function_call":
            state = self._tools.get(item_id)
            if state is None:
                state = _ToolState(
                    tool_index=len(self._tools),
                    call_id=text_or(_string(item.get("call_id")), item_id),
                    name=self._tool_names.decode(_string(item.get("name"))),
                )
                self._tools[item_id] = state
            if state.name == "":
                state.name = self._tool_names.decode(_string(item.get("name")))
            events = [] if state.started else self._close_text()
            events.extend(self._ensure_tool_started(state))
            arguments = item.get("arguments")
            if (
                not state.received_delta
                and isinstance(arguments, str)
                and arguments != ""
            ):
                events.append(self.ledger.emit_tool_delta(state.tool_index, arguments))
                self.generated_output = True
            if not state.stopped:
                events.append(self.ledger.stop_tool_block(state.tool_index))
                state.stopped = True
            return events
        if item_type == "reasoning":
            encrypted = item.get("encrypted_content")
            content = item.get("content")
            events = self._item_readable(item, completed=True)
            state = self._reasoning[item_id]
            carrier = (
                encode_replay(ReplayRecord(self._origin, item))
                if bool(encrypted)
                else None
            )
            if (
                state.block_index is None
                and isinstance(encrypted, str)
                and encrypted != ""
                and isinstance(content, list)
                and any(
                    isinstance(part, dict)
                    and part.get("type") == "reasoning_text"
                    and part.get("text") == ""
                    for part in content
                )
            ):
                events.extend(self._ensure_reasoning_started(state, completed=True))
            if state.block_index is not None:
                if carrier not in (None, ""):
                    events.append(
                        self.ledger.content_block_delta(
                            state.block_index, "signature_delta", carrier
                        )
                    )
                events.append(self.ledger.content_block_stop(state.block_index))
                state.stopped = True
                return events
            if isinstance(encrypted, str) and encrypted != "":
                index = self.ledger.blocks.allocate_index()
                events.append(
                    self.ledger.content_block_start(
                        index, "redacted_thinking", data=carrier
                    )
                )
                events.append(self.ledger.content_block_stop(index))
                self.generated_output = True
                state.stopped = True
                return events
            state.stopped = True
            return events
        return []

    def _ensure_tool_started(self, state: _ToolState) -> list[str]:
        if state.started:
            return []
        state.started = True
        self.generated_output = True
        return [
            self.ledger.start_tool_block(
                state.tool_index,
                state.call_id,
                state.name,
            )
        ]

    def _finish(self, data: JsonObject, *, incomplete: bool) -> list[str]:
        response = data.get("response")
        response = response if isinstance(response, dict) else {}
        events = []
        output = response.get("output")
        if isinstance(output, list):
            for item in output:
                if isinstance(item, dict):
                    events.extend(self._message_refusal(item))
        for state in self._reasoning.values():
            if state.block_index is not None and not state.stopped:
                events.append(self.ledger.content_block_stop(state.block_index))
                state.stopped = True
        for state in self._tools.values():
            if state.started and not state.stopped:
                events.append(self.ledger.stop_tool_block(state.tool_index))
                state.stopped = True
        if self.ledger.blocks.text_started:
            events.append(self.ledger.stop_text_block())
        if self._pad_empty and not self.ledger.has_content_block():
            events.append(self.ledger.start_text_block())
            events.append(self.ledger.emit_text_delta(" "))
            events.append(self.ledger.stop_text_block())
        usage = response.get("usage")
        usage = usage if isinstance(usage, dict) else {}
        input_tokens = _integer(usage.get("input_tokens"))
        output_tokens = _integer(usage.get("output_tokens"))
        details = usage.get("input_tokens_details")
        details = details if isinstance(details, dict) else {}
        cached_tokens = _integer(details.get("cached_tokens"))
        cache_write_tokens = _integer(details.get("cache_write_tokens"))
        usage_fields = anthropic_input_usage_fields(
            input_tokens,
            cache_read_tokens=cached_tokens,
            cache_creation_tokens=cache_write_tokens,
        )
        incomplete_details = response.get("incomplete_details")
        filtered = (
            isinstance(incomplete_details, dict)
            and incomplete_details.get("reason") == "content_filter"
        )
        stop_reason = (
            "refusal"
            if filtered or (len(self._refusals) > 0 and not incomplete)
            else "max_tokens"
            if incomplete
            else "end_turn"
        )
        events.append(
            self.ledger.message_delta(
                self.ledger.final_stop_reason(stop_reason),
                output_tokens
                if output_tokens is not None
                else self.ledger.estimate_output_tokens(),
                input_tokens=input_tokens,
                usage_fields=usage_fields,
            )
        )
        events.append(self.ledger.message_stop())
        self.completed = True
        return events


def responses_stream_failure_from_event(
    event_type: str,
    data: JsonObject,
) -> ResponsesStreamFailure:
    """Retain one native failure event for provider-owned retry decisions."""

    response = data.get("response")
    response = response if isinstance(response, dict) else {}
    error = response.get("error", data.get("error"))
    if not isinstance(error, dict):
        error = data if event_type == "error" else {}
    message = error.get("message")
    code = error.get("code")
    if not bool(code):
        code = error.get("type")
    return ResponsesStreamFailure(
        message
        if isinstance(message, str) and message != ""
        else "OpenAI response failed.",
        code=code if isinstance(code, str) else None,
        body=dict(error),
        event_type=event_type,
        payload=data,
    )


def _string(value: object) -> str:
    return value if isinstance(value, str) else ""


def _part_index(value: object) -> int:
    index = _integer(value)
    return index if index is not None else 0


def _integer(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None
