"""Typed views of arbitrary mock call arguments."""

from collections.abc import Mapping
from typing import Protocol


class MockCall(Protocol):
    @property
    def args(self) -> tuple[object, ...]: ...

    @property
    def kwargs(self) -> Mapping[str, object]: ...


def positional_arguments(call: MockCall) -> tuple[object, ...]:
    return call.args


def keyword_arguments(call: MockCall) -> Mapping[str, object]:
    return call.kwargs
