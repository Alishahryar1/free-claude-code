"""Assertions shared across test suites."""

import asyncio
import logging
from collections.abc import Mapping
from dataclasses import FrozenInstanceError
from types import TracebackType

import pytest
from pydantic import BaseModel, ValidationError

from free_claude_code.core.json_types import is_wire_dict


def assert_frozen_field(instance: object, field: str, replacement: object) -> None:
    """Check both kinds of normal mutation against the object's runtime contract."""
    original: object = getattr(instance, field)
    model = isinstance(instance, BaseModel)
    error = ValidationError if model else FrozenInstanceError
    match = "frozen_instance" if model else None
    with pytest.raises(error, match=match):
        setattr(instance, field, replacement)
    with pytest.raises(error, match=match):
        delattr(instance, field)
    assert getattr(instance, field) == original


def cancel_pending[T](task: asyncio.Future[T], reason: object = None) -> None:
    """Fail if the operation already finished before the test could cancel it."""
    requested = task.cancel(reason)
    assert requested, f"Expected pending work, got {task!r}"


def background_task(name: str) -> asyncio.Task[object]:
    """Return the one unfinished task with this name."""
    tasks: set[asyncio.Task[object]] = asyncio.all_tasks()
    matches = [task for task in tasks if task.get_name() == name]
    assert len(matches) == 1, f"Expected one running {name} task, got {matches}"
    return matches[0]


async def cancel_and_assert_cancelled[T](task: asyncio.Future[T]) -> None:
    """Check that pending work accepts cancellation and propagates it to the waiter."""
    cancel_pending(task)
    with pytest.raises(asyncio.CancelledError):
        await task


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
