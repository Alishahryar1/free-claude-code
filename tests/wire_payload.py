"""Shape assertions for JSON payloads and tagged YAML in contract tests."""

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Protocol, TypeGuard

from ruamel.yaml.comments import TaggedScalar

from free_claude_code.core.json_types import (
    DecimalJsonValue,
    JsonObject,
    JsonTree,
    JsonValue,
    load_json_value,
)

type _Payload[T] = (
    Mapping[str, T]
    | Sequence[T]
    | bool
    | str
    | int
    | float
    | Decimal
    | TaggedScalar
    | None
)


class _JsonResponse(Protocol):
    def json(self) -> JsonValue: ...


def response_payload(response: _JsonResponse) -> JsonValue:
    return response.json()


def response_object(response: _JsonResponse) -> JsonObject:
    return object_payload(response_payload(response))


def object_payload[T](value: _Payload[T]) -> dict[str, T]:
    assert isinstance(value, dict), (
        f"Expected a JSON object, got {type(value).__name__}"
    )
    return value


def decode_object(data: str | bytes | bytearray) -> JsonObject:
    return object_payload(load_json_value(data))


def decode_event(frame: str) -> tuple[str, JsonObject]:
    event, data = frame.rstrip("\r\n").split("\n")
    assert event.startswith("event: ")
    assert data.startswith("data: ")
    return event.removeprefix("event: "), decode_object(data.removeprefix("data: "))


def array_payload[T](value: _Payload[T]) -> list[T]:
    assert isinstance(value, list), f"Expected a JSON array, got {type(value).__name__}"
    return value


def _is_object_array[T](value: JsonTree[T]) -> TypeGuard[list[dict[str, JsonTree[T]]]]:
    return isinstance(value, list) and all(isinstance(item, dict) for item in value)


def object_array[T](value: JsonTree[T]) -> list[dict[str, JsonTree[T]]]:
    assert _is_object_array(value), "Expected a JSON array of objects"
    return value


def string_payload(value: object) -> str:
    assert isinstance(value, str), f"Expected a JSON string, got {type(value).__name__}"
    return value


def int_payload(value: object) -> int:
    assert isinstance(value, int), (
        f"Expected a JSON integer, got {type(value).__name__}"
    )
    return value


def chat_message[T: Decimal | None](
    value: Mapping[str, JsonTree[T]],
) -> dict[str, JsonTree[T]]:
    choice = object_array(value["choices"])[0]
    return object_payload(choice["message"])


def gemini_content[T: Decimal | None](
    value: Mapping[str, JsonTree[T]],
) -> dict[str, JsonTree[T]]:
    candidate = object_array(value["candidates"])[0]
    return object_payload(candidate["content"])


def response_text(value: Mapping[str, DecimalJsonValue], wire: str) -> str:
    if wire == "chat":
        return string_payload(chat_message(value)["content"])
    if wire == "messages":
        parts = object_array(value["content"])
    elif wire == "responses":
        parts = [
            part
            for item in object_array(value["output"])
            for part in object_array(item.get("content", []))
        ]
    else:
        parts = [
            part
            for part in object_array(gemini_content(value)["parts"])
            if part.get("thought") is not True
        ]
    return "".join(string_payload(part.get("text", "")) for part in parts)
