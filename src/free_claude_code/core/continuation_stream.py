"""Map continuation events into an existing public response lifecycle."""

from copy import deepcopy
from dataclasses import replace
from typing import TYPE_CHECKING, Literal
from uuid import uuid4, uuid5

from .chat_completions.response import chat_delta
from .continuation_overlap import ContinuationOverlap
from .delivered_response import (
    DeliveredResponse,
    responses_text_constraint,
)
from .failures import ExecutionFailure, FailureKind
from .gemini.response import gemini_finished, gemini_parts
from .json_types import (
    DecimalJsonObject,
    json_index,
    json_object,
    json_objects,
    json_objects_or_empty,
)
from .openai_responses import is_client_call

if TYPE_CHECKING:
    from .stream_output import CompletedCall


class ContinuationStream:
    """Own only recovery-time mappings; ordinary events remain untouched."""

    def __init__(self, delivered: DeliveredResponse) -> None:
        self.delivered = delivered
        self.active = False
        self.handoff = False
        self._offset = 0
        self._namespace = uuid4()
        self._boundary: list[DecimalJsonObject] = []
        self._expected: dict[Literal["text", "thinking"], str] = {}
        self._overlaps: list[ContinuationOverlap] = []
        self._initial_progress = 0
        self._prefix_items: list[DecimalJsonObject] = []

    @property
    def made_progress(self) -> bool:
        return self.delivered.progress > self._initial_progress

    def begin(self, *, handoff: bool) -> None:
        self.active = True
        self.handoff = handoff
        self._offset = max(self.delivered.items, default=-1) + 1
        self._boundary = self.delivered.closing_events()
        prefix = self.delivered.snapshot().continuation
        assert prefix is not None
        self._expected = {
            channel: prefix.readable_text(channel) for channel in ("text", "thinking")
        }
        self.restart_attempt()
        finalized = deepcopy(self.delivered.items)
        for event in self._boundary:
            if event["type"] == "response.output_item.done":
                finalized[json_index(event["output_index"])] = deepcopy(
                    json_object(event["item"])
                )
        self._prefix_items = [item for _, item in sorted(finalized.items())]

    def restart_attempt(self) -> None:
        """Replace an invisible attempt without losing its finalized prefix."""
        self._namespace = uuid4()
        self._overlaps = [
            ContinuationOverlap(expected, channel=channel)
            for channel, expected in self._expected.items()
        ]
        self._initial_progress = self.delivered.progress

    def boundary(self) -> list[DecimalJsonObject]:
        events = self._boundary
        self._boundary = []
        return events

    def _item_id(self, value: str) -> str:
        return f"{value.split('_')[0]}_{uuid5(self._namespace, value).hex}"

    def map_call_reference(self, call: CompletedCall) -> CompletedCall:
        if not self.active or self.handoff or call.protocol in {"chat", "gemini"}:
            return call
        return replace(
            call,
            position=(call.position[0] + self._offset,),
            item_id=self._item_id(call.item_id) if call.item_id is not None else None,
        )

    def prepare(self, payload: DecimalJsonObject) -> list[DecimalJsonObject]:
        if not self.active:
            return [payload]
        if (
            self.delivered.wire_api == "responses"
            and payload.get("type")
            not in ("response.failed", "response.error", "error")
            and responses_text_constraint(payload) not in (None, "")
        ):
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message="The continuation returned text with a native output contract that cannot be reconstructed.",
                retryable=False,
            )
        if payload.get("type") in (
            "message_start",
            "response.created",
            "response.in_progress",
        ):
            return []
        if self.delivered.wire_api == "chat":
            for choice in json_objects(payload.get("choices", [])):
                delta = chat_delta(choice)
                if (
                    choice.get("logprobs") is not None
                    or choice.get("index") != 0
                    or any(
                        key
                        not in {
                            "role",
                            "content",
                            "reasoning",
                            "reasoning_content",
                            "reasoning_details",
                            "tool_calls",
                        }
                        and value is not None
                        for key, value in delta.items()
                    )
                ):
                    raise ExecutionFailure(
                        kind=FailureKind.UPSTREAM,
                        status_code=502,
                        message="Chat continuation returned an unsupported native output contract.",
                        retryable=False,
                    )
        events = [deepcopy(payload)]
        if not self.handoff:
            for overlap in self._overlaps:
                events = [ready for event in events for ready in overlap.feed(event)]
        return [self._map(event) for event in events]

    def _map(self, data: DecimalJsonObject) -> DecimalJsonObject:
        if self.delivered.wire_api == "chat":
            for key in ("id", "model", "created"):
                if key in self.delivered.header and key in data:
                    data[key] = self.delivered.header[key]
            for choice in json_objects(data.get("choices", [])):
                delta = chat_delta(choice)
                for detail in json_objects(delta.get("reasoning_details", [])):
                    if isinstance(detail.get("id"), str):
                        detail["id"] = self._item_id(detail["id"])
            return data
        if self.delivered.wire_api == "gemini":
            for key in ("responseId", "modelVersion"):
                if key in self.delivered.header:
                    data[key] = self.delivered.header[key]
            return data
        if not self.handoff:
            for key in ("index", "output_index"):
                if isinstance(index := data.get(key), int):
                    data[key] = index + self._offset
            if isinstance(data.get("item_id"), str):
                data["item_id"] = self._item_id(data["item_id"])
            item = data.get("item")
            if isinstance(item, dict) and isinstance(item.get("id"), str):
                item["id"] = self._item_id(item["id"])
        if "response_id" in data:
            data["response_id"] = self.delivered.header.get("id", data["response_id"])
        response = data.get("response")
        if isinstance(response, dict):
            response["id"] = self.delivered.header.get("id", response.get("id"))
            if "created_at" in self.delivered.header:
                response["created_at"] = self.delivered.header["created_at"]
            if not self.handoff:
                for item in json_objects(response.get("output", [])):
                    if isinstance(item.get("id"), str):
                        item["id"] = self._item_id(item["id"])
        return data

    def finalize(self, data: DecimalJsonObject) -> DecimalJsonObject:
        """Finish the response only after preceding frames have been published."""
        if not self.active:
            return data
        if self.delivered.wire_api == "chat":
            if (
                any(
                    choice.get("finish_reason") is not None
                    for choice in json_objects(data.get("choices", []))
                )
                and not self.handoff
                and not self.made_progress
                and not any(
                    any(
                        chat_delta(choice).get(key)
                        for key in (
                            "content",
                            "reasoning",
                            "reasoning_content",
                            "reasoning_details",
                            "tool_calls",
                        )
                    )
                    for choice in json_objects(data.get("choices", []))
                )
            ):
                raise ExecutionFailure(
                    kind=FailureKind.UPSTREAM,
                    status_code=502,
                    message="The provider continuation completed without adding output.",
                    retryable=False,
                    diagnostic_code="continuation_no_new_output",
                )
            _ = data.pop("usage", None)
            return data
        if self.delivered.wire_api == "gemini":
            if (
                gemini_finished(data)
                and not self.handoff
                and not self.made_progress
                and not any(
                    bool(part.get("text")) or bool(part.get("functionCall"))
                    for part in gemini_parts(data)
                )
            ):
                raise ExecutionFailure(
                    kind=FailureKind.UPSTREAM,
                    status_code=502,
                    message="The provider continuation completed without adding output.",
                    retryable=False,
                    diagnostic_code="continuation_no_new_output",
                )
            # After overlap removal, keep an empty terminal valid for SDK chat
            # history. This adds no output and cannot satisfy the progress check.
            for candidate in json_objects(data.get("candidates", [])):
                content = json_object(candidate.get("content", {}))
                if bool(candidate.get("finishReason")) and not bool(
                    content.get("parts")
                ):
                    candidate["content"] = {"role": "model", "parts": [{"text": ""}]}
            # Per-attempt usage cannot describe a synthesized multi-attempt answer.
            _ = data.pop("usageMetadata", None)
            return data
        kind = data.get("type")
        response = data.get("response")
        output = (
            list(json_objects(response.get("output", [])))
            if isinstance(response, dict)
            else []
        )
        terminal = kind in ("response.completed", "response.incomplete", "message_stop")
        terminal |= (
            kind == "message_delta"
            and json_object(data.get("delta", {})).get("stop_reason") is not None
        )
        if (
            terminal
            and not self.handoff
            and not (self.made_progress or self._has_output(output))
        ):
            raise ExecutionFailure(
                kind=FailureKind.UPSTREAM,
                status_code=502,
                message="The provider continuation completed without adding output.",
                retryable=False,
                diagnostic_code="continuation_no_new_output",
            )
        if isinstance(response, dict):
            response["output"] = [
                *deepcopy(self._prefix_items),
                *([] if self.handoff else output),
            ]
            response["usage"] = self.delivered.usage(response["output"])
        elif kind == "message_delta" and "usage" in data:
            data["usage"] = {"output_tokens": self.delivered.output_tokens()}
        return data

    @staticmethod
    def _has_output(items: list[DecimalJsonObject]) -> bool:
        return any(
            is_client_call(item)
            or any(
                bool(part.get("text")) or bool(part.get("refusal"))
                for field in ("content", "summary")
                for part in json_objects_or_empty(item.get(field))
            )
            for item in items
        )
