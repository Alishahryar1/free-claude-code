"""Best-effort token estimates for native Responses requests."""

import json
from collections.abc import Iterator, Mapping, Sequence
from io import StringIO
from typing import NamedTuple

from free_claude_code.core.json_types import JsonValue
from free_claude_code.core.token_estimation import (
    estimate_image_tokens,
    estimate_text_tokens,
)

from .models import OpenAIResponsesRequest

_MAX_ESTIMATE_CHARS_PER_FIELD = 1_000_000


class _ValueStep(NamedTuple):
    value: JsonValue


class _TextStep(NamedTuple):
    text: str


class _QuotedStep(NamedTuple):
    text: str


class _MappingStep(NamedTuple):
    items: Iterator[tuple[str, JsonValue]]
    first: bool


class _SequenceStep(NamedTuple):
    items: Iterator[JsonValue]
    first: bool


type _TraversalStep = (
    _ValueStep | _TextStep | _QuotedStep | _MappingStep | _SequenceStep
)


def estimate_responses_input_tokens(request: OpenAIResponsesRequest) -> int:
    """Estimate only request fields that contribute model input tokens."""

    input_without_images, total = _separate_images(request.input)
    values: tuple[JsonValue, ...] = (
        request.instructions,
        input_without_images,
        request.tools,
    )
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            text = value[:_MAX_ESTIMATE_CHARS_PER_FIELD]
        else:
            text = _bounded_json_text(value, limit=_MAX_ESTIMATE_CHARS_PER_FIELD)
        total += estimate_text_tokens(text)
    return total


def _separate_images(value: JsonValue) -> tuple[JsonValue, int]:
    """Return the input without its images, and what those images cost.

    Only the places that carry images are checked. The same JSON in a tool
    schema or a structured tool result reaches the model as text.
    """
    if isinstance(value, Mapping):
        value = [value]
    if not isinstance(value, list):
        return value, 0
    items, total = _take_images(value)
    for index, item in enumerate(items):
        if not isinstance(item, Mapping):
            continue
        for key in ("content", "output"):
            field = item.get(key)
            if isinstance(field, list):
                kept, cost = _take_images(field)
            elif (
                item.get("type") == "computer_call_output"
                and isinstance(field, Mapping)
                and field.get("type") == "computer_screenshot"
            ):
                kept, cost = None, _image_tokens(field)
            else:
                continue
            if cost > 0:
                item = {**item, key: kept}
                items[index] = item
                total += cost
    return items, total


def _take_images(parts: list[JsonValue]) -> tuple[list[JsonValue], int]:
    kept: list[JsonValue] = []
    total = 0
    for part in parts:
        if isinstance(part, Mapping) and part.get("type") == "input_image":
            total += _image_tokens(part)
        else:
            kept.append(part)
    return kept, total


def _image_tokens(part: Mapping[str, JsonValue]) -> int:
    """Price an image as Messages estimates do: by its data, or a flat cost."""
    url = part.get("image_url")
    if isinstance(url, Mapping):
        url = url.get("url")
    if isinstance(url, str) and url[:5].lower() == "data:":
        return estimate_image_tokens(len(url.partition(",")[2]))
    return estimate_image_tokens()


def _bounded_json_text(value: JsonValue, *, limit: int) -> str:
    """Serialize at most ``limit`` JSON-like characters without copying the rest."""

    output = StringIO()
    stack: list[_TraversalStep] = [_ValueStep(value)]
    while len(stack) > 0 and output.tell() < limit:
        step = stack.pop()
        if isinstance(step, _TextStep):
            _write_bounded(output, step.text, limit=limit)
            continue
        if isinstance(step, _QuotedStep):
            remaining = limit - output.tell()
            if remaining > 0:
                encoded = json.dumps(step.text[:remaining], ensure_ascii=False)
                _write_bounded(output, encoded, limit=limit)
            continue
        if isinstance(step, _MappingStep):
            try:
                key, item = next(step.items)
            except StopIteration:
                _write_bounded(output, "}", limit=limit)
            else:
                stack.extend(
                    (
                        _MappingStep(step.items, False),
                        _ValueStep(item),
                        _TextStep(":"),
                        _QuotedStep(key),
                    )
                )
                if not step.first:
                    stack.append(_TextStep(","))
            continue
        if isinstance(step, _SequenceStep):
            try:
                item = next(step.items)
            except StopIteration:
                _write_bounded(output, "]", limit=limit)
            else:
                stack.extend(
                    (
                        _SequenceStep(step.items, False),
                        _ValueStep(item),
                    )
                )
                if not step.first:
                    stack.append(_TextStep(","))
            continue

        item = step.value
        if isinstance(item, str):
            stack.append(_QuotedStep(item))
        elif isinstance(item, Mapping):
            _write_bounded(output, "{", limit=limit)
            stack.append(_MappingStep(iter(item.items()), True))
        elif isinstance(item, Sequence):
            _write_bounded(output, "[", limit=limit)
            stack.append(_SequenceStep(iter(item), True))
        else:
            _write_bounded(
                output,
                json.dumps(item, ensure_ascii=False),
                limit=limit,
            )
    return output.getvalue()


def _write_bounded(output: StringIO, text: str, *, limit: int) -> None:
    remaining = limit - output.tell()
    if remaining > 0:
        _ = output.write(text[:remaining])
