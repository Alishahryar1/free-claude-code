"""Assertions shared by tests that expect optional results to exist."""

import logging
from collections.abc import Mapping
from types import TracebackType

from free_claude_code.core.json_types import is_wire_dict


def require_present[T](value: T | None) -> T:
    assert value is not None, "Expected a value"
    return value


def record_extra(record: logging.LogRecord) -> Mapping[object, object]:
    extra: object = getattr(record, "extra", None)
    assert is_wire_dict(extra), f"Expected Loguru metadata on {record.name}"
    return extra


def require_exception_info(
    info: tuple[type[BaseException], BaseException, TracebackType | None]
    | tuple[None, None, None]
    | bool
    | None,
) -> tuple[type[BaseException], BaseException, TracebackType | None]:
    assert isinstance(info, tuple)
    kind, error, traceback = info
    assert kind is not None and error is not None
    return kind, error, traceback
