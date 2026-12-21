"""Optional provider containers can carry empty placeholders."""

import pytest

from free_claude_code.core.json_types import (
    JsonValue,
    json_array,
    json_array_or_empty,
    json_object,
    json_object_or_empty,
    json_objects_or_empty,
)


@pytest.mark.parametrize("value", [None, "", False, 0, [], {}])
def test_optional_containers_accept_empty_placeholders(value: JsonValue) -> None:
    assert json_array_or_empty(value) == []
    assert json_object_or_empty(value) == {}
    assert list(json_objects_or_empty(value)) == []


def test_strict_containers_still_reject_missing_values() -> None:
    with pytest.raises(TypeError, match="JSON array"):
        _ = json_array(None)
    with pytest.raises(TypeError, match="JSON object"):
        _ = json_object(None)


def test_optional_containers_validate_nonempty_values_and_items() -> None:
    with pytest.raises(TypeError, match="JSON array"):
        _ = json_array_or_empty({"key": 1})
    with pytest.raises(TypeError, match="JSON object"):
        _ = json_object_or_empty([1])
    with pytest.raises(TypeError, match="JSON object"):
        _ = list(json_objects_or_empty([None]))
    assert list(json_objects_or_empty([{"key": 1}])) == [{"key": 1}]
