"""Convert the delivered native suffix without rewriting the client conversation."""

from collections.abc import Mapping, Sequence
from copy import deepcopy
from typing import Literal

import simplejson

from .anthropic.content import streamed_tool_arguments
from .anthropic.conversion import AnthropicToOpenAIConverter, ReasoningReplayMode
from .anthropic.models import Message, MessagesRequest
from .chat_completions.request import (
    ChatRequest,
    chat_messages_body,
    chat_responses_body,
)
from .gemini.models import Content, GeminiRequest
from .gemini.request import build_gemini_history
from .history_replay import HistoryPath
from .json_types import (
    JsonObject,
    JsonValue,
    json_array,
    json_index,
    json_objects,
    json_objects_or_empty,
    json_text,
    load_json_value,
)
from .openai_responses import (
    OpenAIResponsesRequest,
    build_responses_chat_request,
    build_responses_messages_suffix,
    build_responses_provider_request,
)
from .reasoning import ReasoningPolicy
from .stream_recovery import ContinuationSeed
from .text import display_text

type UpstreamProtocol = Literal["chat", "messages", "responses", "gemini"]


class ContinuationRequest:
    """Own the replaceable readable suffix of one corrected provider source."""

    def __init__(self, protocol: UpstreamProtocol) -> None:
        self.protocol = protocol
        self._injected_rows = 0

    def build(
        self, body: Mapping[str, JsonValue], seed: ContinuationSeed
    ) -> JsonObject:
        result = deepcopy(dict(body))
        field = (
            "input"
            if self.protocol == "responses"
            else "contents"
            if self.protocol == "gemini"
            else "messages"
        )
        history: JsonValue = result.get(field, [])
        if isinstance(history, str):
            history = [{"role": "user", "content": history}]
        elif isinstance(history, dict):
            history = [history]
        if not isinstance(history, list):
            raise TypeError(f"Expected a continuation history array for {field}")
        if self._injected_rows != 0:
            # Targeted opaque-state corrections cannot delete this readable suffix.
            history = history[: -self._injected_rows]
        tail = list(self._history(seed, str(result.get("model", "continuation"))))
        instruction = (
            "The previous provider stream was interrupted. Continue the assistant "
            "response exactly where it stopped. Do not repeat thinking or text "
            "already written."
        )
        if bool(result.get("tools")):
            instruction += (
                " No tool calls from this interrupted assistant turn were delivered "
                "or executed. Any unfinished calls were discarded. Emit the required "
                "tool calls using the provided tools."
            )
        if self.protocol == "gemini":
            tail.append({"role": "user", "parts": [{"text": instruction}]})
        else:
            tail.append(
                {
                    "role": "user",
                    "content": [{"type": "input_text", "text": instruction}]
                    if self.protocol == "responses"
                    else instruction,
                }
            )
        result[field] = [*history, *tail]
        self._injected_rows = len(tail)
        return result

    def _history(self, seed: ContinuationSeed, model: str) -> Sequence[JsonValue]:
        """Project the delivered prefix into this upstream's history format."""
        if self.protocol == "gemini":
            return gemini_continuation(seed, model, allow_pending_calls=False)
        if len(seed.items) == 0:
            return ()
        items = _request_items(seed)
        if seed.wire_api == "chat":
            if self.protocol == "chat":
                return items
            request = ChatRequest.model_validate({"model": model, "messages": items})
            if self.protocol == "messages":
                return json_array(chat_messages_body(request)["messages"])
            return json_array(chat_responses_body(request)["input"])
        if seed.wire_api == "messages":
            if self.protocol == "messages":
                return [{"role": "assistant", "content": items}]
            if self.protocol == "chat":
                # Chat has one answer string. Its ordinary conversation converter
                # inserts paragraph separators between blocks; an interrupted
                # response must instead retain the exact characters delivered.
                text = "".join(
                    json_text(item["text"])
                    for item in items
                    if item.get("type") == "text"
                )
                items = [item for item in items if item.get("type") != "text"]
                if text != "":
                    items.append({"type": "text", "text": text})
            messages = [Message.model_validate({"role": "assistant", "content": items})]
            if self.protocol == "chat":
                return AnthropicToOpenAIConverter.convert_messages(
                    messages, structured_reasoning_details=True
                )
            request = MessagesRequest(model=model, messages=messages)
            return json_array(
                build_responses_provider_request(request, reasoning=ReasoningPolicy())[
                    "input"
                ]
            )
        if seed.wire_api == "responses":
            # A partially published item is local context, not a stored item lookup.
            for item in items:
                _ = item.pop("status", None)
                if self.protocol == "chat" and item.get("type") == "message":
                    parts = list(json_objects_or_empty(item.get("content")))
                    text = "".join(
                        display_text(part.get("text"))
                        for part in parts
                        if part.get("type") == "output_text"
                    )
                    content = [
                        part for part in parts if part.get("type") != "output_text"
                    ]
                    if text != "":
                        content.append({"type": "output_text", "text": text})
                    item["content"] = content
            if self.protocol == "responses":
                return items
            request = OpenAIResponsesRequest.model_validate(
                {"model": model, "input": items}
            )
            if self.protocol == "chat":
                return json_array(
                    build_responses_chat_request(
                        request,
                        reasoning_replay=ReasoningReplayMode.REASONING_CONTENT,
                        structured_reasoning_details=True,
                    ).body["messages"]
                )
            return build_responses_messages_suffix(items)
        request = GeminiRequest.model_validate(
            {"model": model, "contents": [{"role": "model", "parts": items}]}
        )
        return build_gemini_history(request, self.protocol)

    def sent_context(
        self,
        body: JsonObject,
        *,
        source: JsonObject,
        source_paths: Mapping[HistoryPath, HistoryPath],
    ) -> tuple[JsonObject, ...] | None:
        """Capture the injected Gemini suffix after accepted request corrections."""
        if self.protocol != "gemini" or self._injected_rows == 0:
            return None
        start = len(json_array(source["contents"])) - self._injected_rows
        return tuple(
            deepcopy(content)
            for index, content in enumerate(json_objects(body["contents"]))
            if json_index(source_paths[("contents", index)][1]) >= start
        )


def _request_items(seed: ContinuationSeed) -> list[JsonObject]:
    """Copy delivered output with the plain numbers an upstream request can encode."""
    encoded = simplejson.dumps([dict(item) for item in seed.items], use_decimal=True)
    return list(json_objects(load_json_value(encoded)))


def gemini_continuation(
    seed: ContinuationSeed, model: str, *, allow_pending_calls: bool
) -> list[JsonObject]:
    """Build Gemini turns for either a retry or the replay of completed tool calls."""
    if len(seed.items) == 0:
        return []
    from .gemini.native_request import (
        chat_to_gemini,
        messages_to_gemini,
        responses_to_gemini,
    )

    items = [deepcopy(dict(item)) for item in seed.items]
    if seed.wire_api == "gemini":
        # Use the native model's numbers when turning Decimal-bearing frames into an echo.
        content = Content.model_validate({"role": "model", "parts": items})
        return [content.model_dump(mode="json", by_alias=True, exclude_none=True)]
    if seed.wire_api == "chat":
        body = chat_to_gemini(
            ChatRequest.model_validate({"model": model, "messages": items}),
            allow_pending_calls=allow_pending_calls,
        )
    elif seed.wire_api == "messages":
        # Completed public tool blocks retain their streamed JSON deltas.
        for item in items:
            if item.get("type") == "tool_use" and "partial_json" in item:
                item["input"] = load_json_value(
                    streamed_tool_arguments(
                        json_text(item.pop("partial_json")), item.get("input")
                    )
                )
        body = messages_to_gemini(
            MessagesRequest(
                model=model,
                messages=[
                    Message.model_validate({"role": "assistant", "content": items})
                ],
            ),
            allow_pending_calls=allow_pending_calls,
        )
    else:
        body = responses_to_gemini(
            OpenAIResponsesRequest.model_validate({"model": model, "input": items}),
            allow_pending_calls=allow_pending_calls,
        )
    return list(json_objects(body["contents"]))
