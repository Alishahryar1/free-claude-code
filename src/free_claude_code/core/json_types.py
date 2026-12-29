"""Shared JSON value vocabulary for wire and persistence boundaries."""

import json
from collections.abc import Iterator, Mapping, Sequence
from decimal import Decimal
from typing import TypeGuard

# Keep null in the type argument so helpers can infer it for ordinary JSON.
type JsonTree[ExtraScalar] = (
    bool
    | int
    | float
    | str
    | ExtraScalar
    | Sequence[JsonTree[ExtraScalar]]
    | Mapping[str, JsonTree[ExtraScalar]]
)
type JsonValue = JsonTree[None]
type JsonObject = dict[str, JsonValue]
type DecimalJsonValue = JsonTree[Decimal | None]
type DecimalJsonObject = dict[str, DecimalJsonValue]


def load_json_value(data: str | bytes | bytearray) -> JsonValue:
    """Decode JSON using the standard decoder's default value types."""
    value: JsonValue = json.loads(data)
    return value


def json_object[T: Decimal | None](value: JsonTree[T]) -> dict[str, JsonTree[T]]:
    if not isinstance(value, dict):
        raise TypeError("Expected a JSON object")
    return value


def json_objects[T: Decimal | None](
    value: JsonTree[T],
) -> Iterator[dict[str, JsonTree[T]]]:
    for item in json_array(value):
        yield json_object(item)


def json_array[T: Decimal | None](value: JsonTree[T]) -> list[JsonTree[T]]:
    if not isinstance(value, list):
        raise TypeError("Expected a JSON array")
    return value


def json_object_or_empty[T: Decimal | None](
    value: JsonTree[T] | None,
) -> dict[str, JsonTree[T]]:
    """Accept empty provider placeholders only where the object is optional."""
    return json_object(value) if bool(value) else {}


def json_array_or_empty[T: Decimal | None](
    value: JsonTree[T] | None,
) -> list[JsonTree[T]]:
    """Accept empty provider placeholders only where the array is optional."""
    return json_array(value) if bool(value) else []


def json_objects_or_empty[T: Decimal | None](
    value: JsonTree[T] | None,
) -> Iterator[dict[str, JsonTree[T]]]:
    for item in json_array_or_empty(value):
        yield json_object(item)


def normalize_empty_array_field(payload: JsonObject, key: str) -> None:
    """Canonicalize empty provider placeholders in a known array field."""
    value = payload.get(key)
    if isinstance(value, (dict, str)) and len(value) == 0:
        empty: list[JsonValue] = []
        payload[key] = empty


def json_index(value: object) -> int:
    if not isinstance(value, int):
        raise TypeError("Expected an integer index")
    return value


def json_text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("Expected a JSON string")
    return value


def optional_string(value: object) -> str | None:
    return value if isinstance(value, str) else None


def is_wire_dict(value: object) -> TypeGuard[Mapping[object, object]]:
    """Recognize a concrete dictionary without assuming its contents are JSON."""
    return isinstance(value, dict)


def is_list_or_tuple(value: object) -> TypeGuard[Sequence[object]]:
    return isinstance(value, (list, tuple))


def is_wire_mapping(value: object) -> TypeGuard[Mapping[object, object]]:
    """Recognize a mapping from an SDK without assuming its keys or values are JSON."""
    return isinstance(value, Mapping)


def is_wire_sequence(value: object) -> TypeGuard[Sequence[object]]:
    """Recognize SDK arrays while keeping text and binary fields scalar."""
    return isinstance(value, Sequence) and not isinstance(
        value, str | bytes | bytearray
    )


def is_wire_list(value: object) -> TypeGuard[Sequence[object]]:
    """Read an SDK list before inspecting the shape of individual elements."""
    return isinstance(value, list)


def wire_field(item: object, name: str) -> object:
    """Read one field from an SDK object or an already serialized mapping."""
    if is_wire_mapping(item):
        return item.get(name)
    return getattr(item, name, None)


def sdk_field(item: object, name: str) -> object:
    """Read SDK fields that may live in the model's provider-specific extras."""
    if is_wire_mapping(item):
        return item.get(name)
    value = getattr(item, name, None)
    if value is not None:
        return value
    extra = getattr(item, "model_extra", None)
    return extra.get(name) if is_wire_mapping(extra) else None
