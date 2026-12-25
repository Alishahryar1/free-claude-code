"""Client-protocol presenters for the shared Chat Completions transport."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import override

from loguru import logger
from openai.types.chat.chat_completion_chunk import ChatCompletionChunk

from free_claude_code.core.anthropic import ContentType, ThinkTagParser
from free_claude_code.core.anthropic.streaming import map_stop_reason
from free_claude_code.core.chat_completions.response import NativeChatRelay, chat_delta
from free_claude_code.core.chat_completions.tool_calls import (
    ChatSourceOutput,
    ChatToolCallBuffer,
    CompletedChatBatch,
    CompletedChatCall,
    finalize_chat_call,
)
from free_claude_code.core.failures import ExecutionFailure, FailureKind
from free_claude_code.core.json_types import (
    JsonObject,
    json_object,
    json_objects,
    json_objects_or_empty,
    json_text,
    normalize_empty_array_field,
)
from free_claude_code.core.openai_tool_names import OpenAIToolNameCodec
from free_claude_code.core.stream_output import StreamOutput, completed_output
from free_claude_code.providers.canonical_failures import (
    context_window_exceeded_provider_failure,
    is_context_window_finish_reason,
)
from free_claude_code.providers.openai_stream import chunk_choices
from free_claude_code.providers.stream_recovery import TruncatedProviderStreamError

from .native_output import NativeChatStreamOutput
from .profiles import OpenAIChatProfile
from .reasoning_details import StructuredReasoningStream, hide_readable_reasoning
from .stream_output import (
    ORDINARY_REASONING_SOURCE,
    AnthropicChatStreamOutput,
    ChatStreamOutput,
    ChatStreamUsage,
    CompletedToolCall,
)
from .usage import usage_int

_ExtraReasoningEvents = Callable[[JsonObject, ChatStreamOutput], Iterator[str]]


def _iter_visible_text_events(
    output: ChatStreamOutput,
    text: str,
) -> Iterator[str]:
    yield from output.ensure_text_block()
    yield output.emit_text_delta(text)


@dataclass(frozen=True, slots=True)
class ChatCompletionSummary:
    """Totals of one finished Chat stream."""

    finish_reason: str | None
    output_tokens: int
    input_tokens: int
    provider_input_tokens: int | None


class _ChatPresentation(ABC):
    """State shared by native and translated Chat attempts."""

    def __init__(self, output: ChatStreamOutput, *, native: bool) -> None:
        self._output = output
        self._tool_buffer = ChatToolCallBuffer(native=native)
        self._finish_reason: str | None = None
        self._usage_info: object = None
        self._completion: ChatCompletionSummary | None = None

    @property
    def output(self) -> ChatStreamOutput:
        return self._output

    @property
    def usage_info(self) -> object:
        return self._usage_info

    @property
    def completion(self) -> ChatCompletionSummary:
        if self._completion is None:
            raise RuntimeError("stream completion has not been prepared")
        return self._completion

    def abandon(self) -> Iterator[StreamOutput]:
        yield from self._present(self._tool_buffer.abandon())

    @abstractmethod
    def _present(
        self, items: Iterable[ChatSourceOutput | CompletedChatBatch]
    ) -> Iterator[StreamOutput]: ...


class ChatStreamPresenter(_ChatPresentation):
    """Own one discardable OpenAI-chat replay epoch."""

    def __init__(
        self,
        *,
        output: ChatStreamOutput,
        profile: OpenAIChatProfile,
        provider_name: str,
        output_reasoning: bool,
        tool_names: OpenAIToolNameCodec,
        reserved_tool_ids: frozenset[str],
        record_extra_content: Callable[[str, JsonObject], None],
        extra_reasoning_events: _ExtraReasoningEvents,
        tool_argument_aliases: dict[str, dict[str, str]],
    ) -> None:
        super().__init__(output, native=False)
        self._profile = profile
        self._provider_name = provider_name
        self._output_reasoning = output_reasoning
        self._tool_names = tool_names
        self._reserved_tool_ids = set(reserved_tool_ids)
        self._record_extra_content = record_extra_content
        self._extra_reasoning_events = extra_reasoning_events
        self._think_parser = ThinkTagParser()
        self._structured_reasoning = StructuredReasoningStream(
            structured_details=profile.structured_reasoning_details
        )
        self._output.reasoning_replay = self._structured_reasoning
        self._refused = False
        self._raw_stop_seen = False
        self._tool_argument_aliases = tool_argument_aliases
        self._started = False
        self._upstream_finished = False
        self._completed = False

    @property
    def generated_output(self) -> bool:
        return self._output.committed_output

    @property
    def normal_stop_seen(self) -> bool:
        return self._raw_stop_seen or self._finish_reason is not None

    def observe_upstream_chunk(self, chunk: ChatCompletionChunk) -> None:
        choices = chunk_choices(chunk)
        if len(choices) > 0 and choices[0].finish_reason is not None:
            self._raw_stop_seen = True

    def start_events(self) -> Iterator[str]:
        if self._started:
            return
        self._started = True
        yield from self._output.start_events()

    def feed(self, chunk: ChatCompletionChunk) -> Iterator[StreamOutput]:
        if not self._started or self._upstream_finished:
            raise RuntimeError("stream presenter is not accepting chunks")

        choices = chunk_choices(chunk)
        if len(choices) > 0 and choices[0].finish_reason is not None:
            self._finish_reason = choices[0].finish_reason
        payload: JsonObject = chunk.model_dump(mode="json", exclude_unset=True)
        yield from self._present(self._tool_buffer.feed(payload))

    @override
    def _present(
        self, items: Iterable[ChatSourceOutput | CompletedChatBatch]
    ) -> Iterator[StreamOutput]:
        for item in items:
            if isinstance(item, CompletedChatCall):
                call = finalize_chat_call(
                    item,
                    codec=self._tool_names,
                    aliases=self._tool_argument_aliases,
                    reserved_ids=self._reserved_tool_ids,
                )
                function = call.body.get("function")
                if function is None:
                    raise ExecutionFailure(
                        FailureKind.UPSTREAM,
                        502,
                        "Custom Chat calls cannot be represented in this protocol",
                        False,
                    )
                function = json_object(function)
                tool_id = call.body["id"]
                name = function["name"]
                arguments = function["arguments"]
                if (
                    not isinstance(tool_id, str)
                    or not isinstance(name, str)
                    or not isinstance(arguments, str)
                ):
                    raise ExecutionFailure(
                        FailureKind.UPSTREAM,
                        502,
                        "Invalid completed Chat tool call",
                        False,
                    )
                raw_extra = call.body.get("extra_content")
                extra = raw_extra if isinstance(raw_extra, dict) else None
                if extra is not None and len(extra) > 0:
                    self._record_extra_content(tool_id, extra)
                frames = [
                    *self._output.close_content_blocks(),
                    *self._output.emit_complete_tool(
                        call.index,
                        CompletedToolCall(
                            tool_id,
                            name,
                            arguments,
                            extra,
                        ),
                    ),
                ]
                yield completed_output(frames)
            else:
                assert isinstance(item, dict)
                frames = tuple(self._feed_frame(item))
                if len(frames) > 0:
                    yield StreamOutput(frames)

    def _feed_frame(self, chunk: JsonObject) -> Iterator[str]:

        chunk_usage = chunk.get("usage")
        if chunk_usage is not None:
            self._usage_info = chunk_usage

        choices = json_objects_or_empty(chunk.get("choices"))
        choice = next(choices, None)
        if choice is None:
            return

        raw_delta = choice.get("delta")
        finish_reason = choice.get("finish_reason")
        if isinstance(finish_reason, str):
            self._finish_reason = finish_reason
        if raw_delta is None:
            return
        delta = json_object(raw_delta)

        if bool(choice.get("finish_reason")):
            logger.debug(
                "{} finish_reason: {}",
                self._provider_name,
                self._finish_reason,
            )

        field, reasoning = self._profile.native_reasoning_delta(delta)
        yield from self._structured_reasoning.events(
            delta,
            self._output,
            native_reasoning=reasoning if self._output_reasoning else None,
            native_field=field,
            output_reasoning=self._output_reasoning,
        )

        yield from self._extra_reasoning_events(delta, self._output)

        refusal = delta.get("refusal")
        if isinstance(self._output, AnthropicChatStreamOutput) and bool(refusal):
            self._refused = True
            yield from _iter_visible_text_events(self._output, json_text(refusal))
        content = delta.get("content")
        if bool(content):
            for part in self._think_parser.feed(json_text(content)):
                if part.type == ContentType.THINKING:
                    if not self._output_reasoning:
                        continue
                    yield from self._output.ensure_reasoning_block(
                        source=ORDINARY_REASONING_SOURCE
                    )
                    yield self._output.emit_reasoning_delta(
                        part.content, source=ORDINARY_REASONING_SOURCE
                    )
                else:
                    yield from _iter_visible_text_events(self._output, part.content)

    def finish_upstream(self) -> Iterator[str]:
        if self._upstream_finished:
            return
        if self._finish_reason is None:
            raise TruncatedProviderStreamError(
                "Provider stream ended without finish_reason."
            )
        if is_context_window_finish_reason(self._finish_reason):
            raise context_window_exceeded_provider_failure()
        remaining = self._think_parser.flush()
        if remaining is not None:
            if remaining.type == ContentType.THINKING:
                if self._output_reasoning:
                    yield from self._output.ensure_reasoning_block(
                        source=ORDINARY_REASONING_SOURCE
                    )
                    yield self._output.emit_reasoning_delta(
                        remaining.content, source=ORDINARY_REASONING_SOURCE
                    )
            else:
                yield from _iter_visible_text_events(self._output, remaining.content)

        yield from self._output.flush_reasoning_replay()
        self._upstream_finished = True

    def prepare_completion(self, *, pad_empty: bool) -> Iterator[str]:
        if not self._upstream_finished or self._completion is not None:
            raise RuntimeError("stream completion cannot be prepared")

        has_emitted_tool = self._output.has_emitted_tool_block()
        has_content_blocks = self._output.has_content_block()
        if pad_empty and (
            not has_content_blocks
            or (
                not has_emitted_tool
                and self._output.accumulated_text.strip() == ""
                and self._output.accumulated_reasoning.strip() != ""
            )
        ):
            yield from self._output.ensure_text_block()
            yield self._output.emit_text_delta(" ")

        yield from self._output.close_all_blocks()

        completion = usage_int(self._usage_info, "completion_tokens")
        output_tokens = (
            completion
            if isinstance(completion, int)
            else self._output.estimate_output_tokens()
        )
        provider_input = usage_int(self._usage_info, "prompt_tokens")
        input_tokens = (
            provider_input if provider_input is not None else self._output.input_tokens
        )
        self._completion = ChatCompletionSummary(
            finish_reason=self._finish_reason,
            output_tokens=output_tokens,
            input_tokens=input_tokens,
            provider_input_tokens=provider_input,
        )

    def terminal_events(self, *, usage: ChatStreamUsage) -> Iterator[str]:
        if self._completed:
            return
        completion = self.completion
        stop_reason = map_stop_reason(completion.finish_reason)
        if self._refused and stop_reason != "max_tokens":
            stop_reason = "refusal"
        yield from self._output.finish_success(
            stop_reason=stop_reason,
            usage=usage,
        )
        self._completed = True


def native_chunk_payload(chunk: ChatCompletionChunk) -> JsonObject:
    """Normalize empty provider arrays at the native Chat SDK boundary."""
    payload: JsonObject = chunk.model_dump(mode="json", exclude_unset=True)
    normalize_empty_array_field(payload, "choices")
    if isinstance(choices := payload.get("choices"), list):
        for choice in choices:
            if not isinstance(choice, dict) or not isinstance(
                delta := choice.get("delta"), dict
            ):
                continue
            for field in ("tool_calls", "reasoning_details"):
                normalize_empty_array_field(delta, field)
    return payload


class NativeChatStreamPresenter(_ChatPresentation):
    """Relay native Chat chunks without building translation state."""

    def __init__(
        self,
        *,
        output: NativeChatStreamOutput,
        choices: int,
        output_reasoning: bool = True,
    ) -> None:
        super().__init__(output, native=True)
        self._output_reasoning = output_reasoning
        self._relay = NativeChatRelay(output.chat.model, choices=choices)
        self._generated = False

    @property
    def generated_output(self) -> bool:
        return self._generated

    @property
    def normal_stop_seen(self) -> bool:
        return self._relay.normal_stop_seen

    def observe_upstream_chunk(self, chunk: ChatCompletionChunk) -> None:
        pass

    def start_events(self) -> Iterable[str]:
        return ()

    def feed(self, chunk: ChatCompletionChunk) -> Iterator[StreamOutput]:
        payload = native_chunk_payload(chunk)
        if chunk.usage is not None:
            self._usage_info = chunk.usage
        for choice in json_objects(payload.get("choices", [])):
            finish_reason = choice.get("finish_reason")
            if isinstance(finish_reason, str):
                self._finish_reason = finish_reason
            delta = chat_delta(choice)
            if not self._output_reasoning:
                hide_readable_reasoning(delta)
            self._generated |= any(
                value for key, value in delta.items() if key != "role"
            )
        yield from self._present(self._tool_buffer.feed(payload))

    @override
    def _present(
        self, items: Iterable[ChatSourceOutput | CompletedChatBatch]
    ) -> Iterator[StreamOutput]:
        for item in items:
            if isinstance(item, CompletedChatBatch):
                yield completed_output(self._relay.feed(frame) for frame in item.frames)
            else:
                assert isinstance(item, dict)
                yield StreamOutput((self._relay.feed(item),))

    def finish_upstream(self) -> Iterable[str]:
        if not self._relay.normal_stop_seen:
            raise TruncatedProviderStreamError(
                "Native Chat stream ended before all choices completed"
            )
        return ()

    def prepare_completion(self, *, pad_empty: bool) -> Iterable[str]:
        provider_input = usage_int(self._usage_info, "prompt_tokens")
        completion = usage_int(self._usage_info, "completion_tokens")
        self._completion = ChatCompletionSummary(
            self._finish_reason,
            completion if completion is not None else 0,
            provider_input if provider_input is not None else self._output.input_tokens,
            provider_input,
        )
        return ()

    def terminal_events(self, *, usage: ChatStreamUsage) -> Iterator[str]:
        yield from self._relay.finish()
